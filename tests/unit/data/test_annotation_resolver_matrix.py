"""B1.2 final support-matrix and no-fallback regression tests."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from fleet_miner.data.annotations import (
    CANONICAL_GROUND_TRUTH_REFS_V1,
    YOLO_DETECTION_TXT_V1,
    YoloDetectionAnnotationResolver,
    YoloLabelRoot,
    build_annotation_resolver_registry,
    register_configured_yolo_detection_resolver,
)
from fleet_miner.data.errors import AnnotationResolverNotSupportedError
from fleet_miner.domain.enums import AnnotationResolutionOutcome, PerceptionTask
from fleet_miner.domain.models import AnnotationResolutionRequest, ArtifactReference, FrameRecord


def _request(
    task: PerceptionTask,
    *,
    dialect: str | None = CANONICAL_GROUND_TRUTH_REFS_V1,
    refs: tuple[ArtifactReference, ...] | None = None,
    capabilities: tuple[PerceptionTask, ...] | None = None,
    model_id: str | None = None,
    image_uri: str = "frame.jpg",
) -> AnnotationResolutionRequest:
    return AnnotationResolutionRequest(
        frame=FrameRecord(
            dataset_id="dataset-1",
            frame_id="frame-1",
            native_id="native-1",
            image_uri=image_uri,
            task_capabilities=capabilities,
            ground_truth_refs=None if refs is None else {task: refs},
        ),
        perception_task=task,
        annotation_dialect=dialect,
        model_id=model_id,
    )


def _ref(task: PerceptionTask) -> ArtifactReference:
    artifact_type = {
        PerceptionTask.DETECTION: "detection_ground_truth",
        PerceptionTask.SEGMENTATION: "segmentation_ground_truth",
        PerceptionTask.DEPTH: "depth_ground_truth",
    }[task]
    return ArtifactReference(uri=f"ground-truth/{task.value}.bin", artifact_type=artifact_type, format="bin")


@pytest.mark.parametrize("source_type", ("canonical_manifest", "custom_manifest"))
@pytest.mark.parametrize("task", tuple(PerceptionTask))
def test_canonical_and_custom_manifest_matrix_preserves_task_aware_reference_semantics(
    source_type: str,
    task: PerceptionTask,
) -> None:
    registry = build_annotation_resolver_registry()
    valid = _request(task, refs=(_ref(task),), capabilities=(task,))
    absent = _request(task, capabilities=(task,))
    empty = _request(task, refs=(), capabilities=(task,))

    assert registry.resolve(source_type, valid).outcome is AnnotationResolutionOutcome.VALID
    assert registry.resolve(source_type, absent).outcome is AnnotationResolutionOutcome.MISSING
    empty_result = registry.resolve(source_type, empty)
    assert empty_result.outcome is AnnotationResolutionOutcome.VALID
    assert empty_result.ground_truth_refs == ()
    assert empty_result.evidence["reference_count"] == 0


def test_canonical_resolver_distinguishes_missing_empty_and_nonempty_task_evidence() -> None:
    registry = build_annotation_resolver_registry()
    task = PerceptionTask.DETECTION

    missing = registry.resolve("canonical_manifest", _request(task, capabilities=(task,)))
    absent_task = registry.resolve(
        "canonical_manifest",
        AnnotationResolutionRequest(
            frame=FrameRecord(
                dataset_id="dataset-1", frame_id="other-task", native_id="other-task", image_uri="frame.jpg",
                ground_truth_refs={PerceptionTask.SEGMENTATION: ()},
            ),
            perception_task=task,
            annotation_dialect=CANONICAL_GROUND_TRUTH_REFS_V1,
        ),
    )
    empty = registry.resolve("canonical_manifest", _request(task, refs=()))
    nonempty = registry.resolve("canonical_manifest", _request(task, refs=(_ref(task),)))

    assert missing.outcome is AnnotationResolutionOutcome.MISSING
    assert absent_task.outcome is AnnotationResolutionOutcome.MISSING
    assert empty.outcome is AnnotationResolutionOutcome.VALID
    assert empty.ground_truth_refs == ()
    assert empty.evidence["reference_count"] == 0
    assert nonempty.outcome is AnnotationResolutionOutcome.VALID
    assert nonempty.evidence["reference_count"] == 1


@pytest.mark.parametrize("task", (PerceptionTask.SEGMENTATION, PerceptionTask.DEPTH))
def test_canonical_segmentation_and_depth_capability_conflict_is_invalid(task: PerceptionTask) -> None:
    result = build_annotation_resolver_registry().resolve(
        "canonical_manifest",
        _request(task, refs=(_ref(task),), capabilities=(PerceptionTask.DETECTION,)),
    )

    assert result.outcome is AnnotationResolutionOutcome.INVALID
    assert result.reason_code == "TASK_CAPABILITY_MISMATCH"


@pytest.mark.parametrize(
    ("source_type", "annotation_request"),
    [
        ("canonical_manifest", _request(PerceptionTask.DETECTION, dialect=None)),
        ("canonical_manifest", _request(PerceptionTask.DETECTION, dialect="OTHER")),
        ("folder", _request(PerceptionTask.DETECTION, dialect=CANONICAL_GROUND_TRUTH_REFS_V1)),
        ("folder", _request(PerceptionTask.DETECTION, dialect=YOLO_DETECTION_TXT_V1)),
        ("unknown_source", _request(PerceptionTask.DETECTION)),
        ("kitti_depth", _request(PerceptionTask.DETECTION)),
    ],
)
def test_default_registry_has_no_source_task_or_dialect_fallback(
    source_type: str,
    annotation_request: AnnotationResolutionRequest,
) -> None:
    with pytest.raises(AnnotationResolverNotSupportedError):
        build_annotation_resolver_registry().resolve(source_type, annotation_request)


@pytest.mark.parametrize("source_type", ("nuscenes", "bdd100k", "waymo_open"))
@pytest.mark.parametrize("task", tuple(PerceptionTask))
def test_built_in_native_annotation_resolution_is_explicitly_unsupported(
    source_type: str,
    task: PerceptionTask,
) -> None:
    with pytest.raises(AnnotationResolverNotSupportedError):
        build_annotation_resolver_registry().resolve(source_type, _request(task))


@pytest.mark.parametrize("task", (PerceptionTask.DETECTION, PerceptionTask.SEGMENTATION))
def test_kitti_non_depth_resolution_is_unsupported(task: PerceptionTask) -> None:
    with pytest.raises(AnnotationResolverNotSupportedError):
        build_annotation_resolver_registry().resolve("kitti_depth", _request(task))


def test_kitti_depth_is_evaluation_only_canonical_reference_handling() -> None:
    registry = build_annotation_resolver_registry()
    valid = _request(PerceptionTask.DEPTH, refs=(_ref(PerceptionTask.DEPTH),), capabilities=(PerceptionTask.DEPTH,))
    missing = _request(PerceptionTask.DEPTH, capabilities=(PerceptionTask.DEPTH,))

    assert registry.resolve("kitti_depth", valid).outcome is AnnotationResolutionOutcome.VALID
    assert registry.resolve("kitti_depth", missing).outcome is AnnotationResolutionOutcome.MISSING


def test_explicit_folder_yolo_registration_is_detection_only_and_model_independent(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (labels / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    registry = build_annotation_resolver_registry()
    register_configured_yolo_detection_resolver(
        registry,
        image_root_uri=str(images),
        label_roots=(YoloLabelRoot("labels", str(labels)),),
    )

    yolo = registry.resolve(
        "folder",
        _request(PerceptionTask.DETECTION, dialect=YOLO_DETECTION_TXT_V1, model_id="yolo11s"),
    )
    detr = registry.resolve(
        "folder",
        _request(PerceptionTask.DETECTION, dialect=YOLO_DETECTION_TXT_V1, model_id="detr-resnet-50"),
    )

    assert yolo.model_dump() == detr.model_dump()
    for task in (PerceptionTask.SEGMENTATION, PerceptionTask.DEPTH):
        with pytest.raises(AnnotationResolverNotSupportedError):
            registry.resolve("folder", _request(task, dialect=YOLO_DETECTION_TXT_V1))


def test_yolo_resolver_contains_no_model_or_heuristic_path_fallback() -> None:
    source = inspect.getsource(YoloDetectionAnnotationResolver)

    assert "model_id" not in source
    assert "model_family" not in source
    assert "rglob" not in source
    assert ".glob(" not in source
    assert ".name" not in source
