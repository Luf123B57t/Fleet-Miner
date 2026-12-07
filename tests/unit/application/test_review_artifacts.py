from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fleet_miner.application.review_artifacts import (
    ReviewArtifactResolver,
    ReviewArtifactUnavailableError,
)
from fleet_miner.local_uri import is_windows_absolute_path, local_path_from_uri


def test_local_path_parser_classifies_windows_paths_and_decodes_file_uris() -> None:
    assert is_windows_absolute_path(r"F:\data\fleet") is True
    assert is_windows_absolute_path("F:/data/fleet") is True
    assert is_windows_absolute_path("https://example.com/image.jpg") is False
    assert str(local_path_from_uri("file:///F:/data/fleet/image%2001.jpg")).replace("\\", "/") == "F:/data/fleet/image 01.jpg"


def test_source_artifact_allows_product_and_legacy_image_roots(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    image = dataset_root / "images" / "frame.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"source-image")
    resolver = ReviewArtifactResolver(artifact_root=tmp_path / "artifacts", data_root=tmp_path / "data")
    record = {"frame": {"image_uri": str(image)}}

    for root in (dataset_root, dataset_root / "images"):
        descriptor = resolver.describe(run_id="run-1", dataset_id="dataset-1", frame_id="frame-1", record=record, dataset_root_uri=str(root))
        assert descriptor[0].available is True
        assert resolver.render(artifact_type="source", record=record, dataset_root_uri=str(root)) == (b"source-image", "image/jpeg")


def test_source_artifact_rejects_outside_dataset_root(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    image = tmp_path / "outside" / "frame.jpg"
    dataset_root.mkdir()
    image.parent.mkdir()
    image.write_bytes(b"outside")
    resolver = ReviewArtifactResolver(artifact_root=tmp_path / "artifacts", data_root=tmp_path / "data")

    with pytest.raises(ReviewArtifactUnavailableError):
        resolver.render(artifact_type="source", record={"frame": {"image_uri": str(image)}}, dataset_root_uri=str(dataset_root))


@pytest.mark.skipif(os.name != "nt", reason="Windows path behavior")
@pytest.mark.parametrize("forward_slashes", [False, True])
def test_windows_source_artifact_paths_are_allowed(tmp_path: Path, forward_slashes: bool) -> None:
    dataset_root = tmp_path / "dataset"
    image = dataset_root / "images" / "frame.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"windows-source")
    dataset_root_uri = str(dataset_root)
    image_uri = str(image)
    if forward_slashes:
        dataset_root_uri = dataset_root_uri.replace("\\", "/")
        image_uri = image_uri.replace("\\", "/")
    resolver = ReviewArtifactResolver(artifact_root=tmp_path / "artifacts", data_root=tmp_path / "data")
    record = {"frame": {"image_uri": image_uri}}

    assert resolver.describe(run_id="run-1", dataset_id="dataset-1", frame_id="frame-1", record=record, dataset_root_uri=dataset_root_uri)[0].available is True
    assert resolver.render(artifact_type="source", record=record, dataset_root_uri=dataset_root_uri) == (b"windows-source", "image/jpeg")


def test_dense_review_artifacts_render_as_png_without_path_leak(tmp_path: Path) -> None:
    mask = tmp_path / "mask.npy"
    depth = tmp_path / "depth.npy"
    np.save(mask, np.array([[0, 1], [2, 3]], dtype=np.int64), allow_pickle=False)
    np.save(depth, np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), allow_pickle=False)
    resolver = ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path)
    record = {
        "frame": {"image_uri": "s3://bucket/frame.jpg"},
        "perception_output": {
            "task_type": "segmentation",
            "mask_ref": {"uri": str(mask), "artifact_type": "segmentation-mask"},
        },
    }
    content, media_type = resolver.render(artifact_type="segmentation_mask", record=record)
    assert content.startswith(b"\x89PNG")
    assert media_type == "image/png"
    rendered_mask = Image.open(BytesIO(content))
    assert rendered_mask.mode == "RGB"
    assert len({tuple(color) for color in np.asarray(rendered_mask).reshape(-1, 3)}) == 4
    depth_record = {
        "frame": {"image_uri": "s3://bucket/frame.jpg"},
        "perception_output": {
            "task_type": "depth",
            "depth_map_ref": {"uri": str(depth), "artifact_type": "depth-map"},
        },
    }
    assert resolver.render(artifact_type="depth_preview", record=depth_record)[1] == "image/png"


def test_probability_map_is_a_safe_bounded_artifact_stream(tmp_path: Path) -> None:
    probability = tmp_path / "probability.npy"
    np.save(probability, np.array([[0.1, 0.9]], dtype=np.float32), allow_pickle=False)
    resolver = ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path)
    record = {
        "frame": {"image_uri": "missing.jpg"},
        "perception_output": {
            "task_type": "segmentation",
            "mask_ref": {"uri": str(probability), "artifact_type": "segmentation-mask"},
            "probability_map_ref": {"uri": str(probability), "artifact_type": "probability-map"},
        },
    }
    descriptors = resolver.describe(run_id="run-1", dataset_id="dataset-1", frame_id="frame-1", record=record)
    probability_descriptor = next(item for item in descriptors if item.artifact_type == "segmentation_probability_map")
    assert probability_descriptor.available is True
    content, media_type = resolver.render(artifact_type="segmentation_probability_map", record=record)
    assert content == probability.read_bytes()
    assert media_type == "application/x-npy"


def test_review_artifact_resolver_rejects_traversal_and_remote_paths(tmp_path: Path) -> None:
    resolver = ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path)
    with pytest.raises(ReviewArtifactUnavailableError):
        resolver.render(
            artifact_type="segmentation_mask",
            record={
                "perception_output": {
                    "mask_ref": {"uri": str(tmp_path.parent / "outside.npy"), "artifact_type": "mask"}
                }
            },
        )
    with pytest.raises(ReviewArtifactUnavailableError):
        resolver.render(
            artifact_type="source",
            record={"frame": {"image_uri": "https://example.invalid/frame.jpg"}},
        )


def test_segmentation_review_png_matches_source_geometry_without_mutating_mask(tmp_path: Path) -> None:
    from PIL import Image

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.npy"
    Image.new("RGB", (640, 360), color=(10, 20, 30)).save(source)
    raw_mask = np.array([[0, 0], [1, 2]], dtype=np.int64)
    np.save(mask, raw_mask, allow_pickle=False)
    resolver = ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path)
    record = {
        "frame": {"image_uri": str(source)},
        "perception_output": {
            "task_type": "segmentation",
            "mask_ref": {"uri": str(mask), "artifact_type": "segmentation-mask"},
        },
    }

    content, media_type = resolver.render(
        artifact_type="segmentation_mask",
        record=record,
        model_id="segformer-b0-ade512",
    )

    assert media_type == "image/png"
    rendered = Image.open(BytesIO(content))
    assert rendered.size == (640, 360)
    assert rendered.mode == "RGB"
    assert np.array_equal(np.load(mask, allow_pickle=False), raw_mask)


def test_segmentation_review_resize_uses_nearest_class_indices(tmp_path: Path) -> None:
    from PIL import Image

    source = tmp_path / "source.png"
    mask = tmp_path / "mask.npy"
    Image.new("RGB", (6, 6)).save(source)
    np.save(mask, np.array([[0, 0], [1, 2]], dtype=np.int64), allow_pickle=False)
    resolver = ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path)
    record = {
        "frame": {"image_uri": str(source)},
        "perception_output": {"mask_ref": {"uri": str(mask), "artifact_type": "segmentation-mask"}},
    }

    content, _ = resolver.render(
        artifact_type="segmentation_mask",
        record=record,
        model_id="segformer-b0-ade512",
    )

    resized = np.asarray(Image.open(BytesIO(content)))
    expected = {
        ReviewArtifactResolver._color_for_class(class_id, model_id="segformer-b0-ade512")
        for class_id in (0, 1, 2)
    }
    assert {tuple(color) for color in resized.reshape(-1, 3)}.issubset(expected)


def test_segmentation_review_colors_are_deterministic_and_class_distinct(tmp_path: Path) -> None:
    mask = tmp_path / "mask.npy"
    np.save(mask, np.array([[0, 1], [2, 2]], dtype=np.int64), allow_pickle=False)
    resolver = ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path)
    record = {
        "perception_output": {
            "task_type": "segmentation",
            "mask_ref": {"uri": str(mask), "artifact_type": "segmentation-mask"},
        }
    }

    first, _ = resolver.render(artifact_type="segmentation_mask", record=record, model_id="segformer-b0-ade512")
    second, _ = resolver.render(artifact_type="segmentation_mask", record=record, model_id="segformer-b0-ade512")

    assert np.array_equal(np.asarray(Image.open(BytesIO(first))), np.asarray(Image.open(BytesIO(second))))
    assert len({tuple(color) for color in np.asarray(Image.open(BytesIO(first))).reshape(-1, 3)}) == 3


def test_segmentation_legend_uses_recipe_labels_for_present_classes_only(tmp_path: Path) -> None:
    mask = tmp_path / "mask.npy"
    np.save(mask, np.array([[0, 2], [2, 6]], dtype=np.int64), allow_pickle=False)
    resolver = ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path)
    record = {
        "perception_output": {
            "task_type": "segmentation",
            "mask_ref": {"uri": str(mask), "artifact_type": "segmentation-mask"},
        }
    }

    legend = resolver.segmentation_legend(record=record, model_id="segformer-b0-ade512")

    assert [(item.class_id, item.class_name) for item in legend] == [(0, "wall"), (2, "sky"), (6, "road")]
    assert all(item.color.startswith("#") and len(item.color) == 7 for item in legend)


def test_segmentation_mask_falls_back_to_native_size_without_source(tmp_path: Path) -> None:
    from PIL import Image

    mask = tmp_path / "mask.npy"
    np.save(mask, np.array([[0, 1], [2, 2]], dtype=np.int64), allow_pickle=False)
    resolver = ReviewArtifactResolver(artifact_root=tmp_path, data_root=tmp_path)
    record = {
        "frame": {"image_uri": str(tmp_path / "missing.png")},
        "perception_output": {"mask_ref": {"uri": str(mask), "artifact_type": "segmentation-mask"}},
    }

    content, media_type = resolver.render(artifact_type="segmentation_mask", record=record)

    assert media_type == "image/png"
    assert Image.open(BytesIO(content)).size == (2, 2)
