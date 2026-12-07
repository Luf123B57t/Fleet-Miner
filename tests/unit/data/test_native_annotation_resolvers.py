from pathlib import Path

import numpy as np
from PIL import Image

from fleet_miner.data.annotations import (
    DEPTH_NPY_V1,
    SEGMENTATION_MASK_PNG_V1,
    SegmentationMaskAnnotationResolver,
    DepthMapAnnotationResolver,
)
from fleet_miner.domain.enums import AnnotationResolutionOutcome, PerceptionTask
from fleet_miner.domain.models import AnnotationResolutionRequest, FrameRecord


def _request(image: Path, task: PerceptionTask, dialect: str) -> AnnotationResolutionRequest:
    return AnnotationResolutionRequest(
        frame=FrameRecord(dataset_id="d", frame_id="f", native_id="a.jpg", image_uri=str(image)),
        perception_task=task,
        annotation_dialect=dialect,
    )


def test_folder_segmentation_png_returns_artifact_reference(tmp_path: Path) -> None:
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir(); labels.mkdir()
    image = images / "a.jpg"; Image.new("RGB", (4, 3)).save(image)
    Image.fromarray(np.zeros((3, 4), dtype=np.uint8)).save(labels / "a.png")
    result = SegmentationMaskAnnotationResolver(source_type="folder", image_root_uri=str(images), label_root_uri=str(labels), dialect=SEGMENTATION_MASK_PNG_V1).resolve(_request(image, PerceptionTask.SEGMENTATION, SEGMENTATION_MASK_PNG_V1))
    assert result.outcome is AnnotationResolutionOutcome.VALID
    assert result.ground_truth_refs and result.ground_truth_refs[0].shape == (3, 4)


def test_folder_depth_npy_rejects_shape_mismatch(tmp_path: Path) -> None:
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir(); labels.mkdir()
    image = images / "a.jpg"; Image.new("RGB", (4, 3)).save(image)
    np.save(labels / "a.npy", np.ones((2, 2), dtype=np.float32))
    result = DepthMapAnnotationResolver(source_type="folder", image_root_uri=str(images), label_root_uri=str(labels), dialect=DEPTH_NPY_V1, depth_type="relative", depth_scale=None, invalid_value=None).resolve(_request(image, PerceptionTask.DEPTH, DEPTH_NPY_V1))
    assert result.outcome is AnnotationResolutionOutcome.INVALID
    assert result.reason_code == "DEPTH_SHAPE_MISMATCH"


def test_manifest_annotation_uri_is_resolved_under_dataset_root(tmp_path: Path) -> None:
    image = tmp_path / "images" / "a.jpg"; image.parent.mkdir()
    labels = tmp_path / "labels"; labels.mkdir()
    Image.new("RGB", (2, 2)).save(image)
    np.save(labels / "a.npy", np.ones((2, 2), dtype=np.float32))
    frame = FrameRecord(dataset_id="d", frame_id="f", native_id="a", image_uri="images/a.jpg", metadata={"_fleet_miner_annotation": {"uri": "labels/a.npy"}})
    result = DepthMapAnnotationResolver(source_type="custom_manifest", image_root_uri=None, label_root_uri=str(tmp_path), dialect=DEPTH_NPY_V1, depth_type="relative", depth_scale=None, invalid_value=None).resolve(AnnotationResolutionRequest(frame=frame, perception_task=PerceptionTask.DEPTH, annotation_dialect=DEPTH_NPY_V1))
    assert result.outcome is AnnotationResolutionOutcome.VALID


def test_manifest_annotation_uri_traversal_is_invalid(tmp_path: Path) -> None:
    image = tmp_path / "a.jpg"; Image.new("RGB", (2, 2)).save(image)
    frame = FrameRecord(dataset_id="d", frame_id="f", native_id="a", image_uri=str(image), metadata={"_fleet_miner_annotation": {"uri": "../outside.npy"}})
    result = DepthMapAnnotationResolver(source_type="custom_manifest", image_root_uri=None, label_root_uri=str(tmp_path), dialect=DEPTH_NPY_V1, depth_type="relative", depth_scale=None, invalid_value=None).resolve(AnnotationResolutionRequest(frame=frame, perception_task=PerceptionTask.DEPTH, annotation_dialect=DEPTH_NPY_V1))
    assert result.outcome is AnnotationResolutionOutcome.INVALID
    assert result.reason_code == "ANNOTATION_PATH_OUTSIDE_ROOT"
