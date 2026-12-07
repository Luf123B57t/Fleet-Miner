import hashlib
from pathlib import Path

import pytest

from fleet_miner.data.annotations import (
    YOLO_DETECTION_TXT_V1,
    YoloDetectionAnnotationResolver,
    YoloLabelRoot,
    build_annotation_resolver_registry,
    register_configured_yolo_detection_resolver,
)
from fleet_miner.data.errors import AnnotationResolverNotSupportedError, DatasetValidationError
from fleet_miner.domain.enums import AnnotationResolutionOutcome, PerceptionTask
from fleet_miner.domain.models import AnnotationResolutionRequest, FrameRecord


def _request(
    image_uri: str,
    *,
    task: PerceptionTask = PerceptionTask.DETECTION,
    dialect: str | None = YOLO_DETECTION_TXT_V1,
    model_id: str | None = None,
) -> AnnotationResolutionRequest:
    return AnnotationResolutionRequest(
        frame=FrameRecord(
            dataset_id="dataset-1",
            frame_id="frame-1",
            native_id="native-1",
            image_uri=image_uri,
            task_capabilities=(PerceptionTask.DETECTION,),
        ),
        perception_task=task,
        annotation_dialect=dialect,
        model_id=model_id,
    )


def _resolver(images: Path, *roots: YoloLabelRoot) -> YoloDetectionAnnotationResolver:
    return YoloDetectionAnnotationResolver(str(images), tuple(roots))


def _root(source_id: str, path: Path) -> YoloLabelRoot:
    return YoloLabelRoot(source_id=source_id, root_uri=str(path))


def test_independent_sibling_roots_map_nested_frame_with_suffix_replacement(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    image = images / "camera" / "front" / "a.jpeg"
    label = labels / "camera" / "front" / "a.txt"
    image.parent.mkdir(parents=True)
    label.parent.mkdir(parents=True)
    image.write_bytes(b"not decoded by resolver")
    content = b"0 0.5 0.5 0.2 0.2\n"
    label.write_bytes(content)

    result = _resolver(images, _root("primary", labels)).resolve(_request(str(image)))

    assert result.outcome is AnnotationResolutionOutcome.VALID
    assert result.ground_truth_refs is not None
    assert result.ground_truth_refs[0].uri == str(label.resolve())
    assert result.ground_truth_refs[0].artifact_type == "detection_ground_truth"
    assert result.ground_truth_refs[0].format == "txt"
    assert result.ground_truth_refs[0].checksum == hashlib.sha256(content).hexdigest()
    assert result.provenance.source_ref == "camera/front/a.txt"
    assert result.provenance.evidence == {
        "annotation_dialect": YOLO_DETECTION_TXT_V1,
        "annotation_present": True,
        "label_source_id": "primary",
        "relative_label_path": "camera/front/a.txt",
        "object_count": 1,
    }
    assert str(labels.resolve()) not in result.provenance.model_dump_json()
    assert str(labels.resolve()) not in str(result.evidence)


@pytest.mark.parametrize("content", [b"", b" \t\n\n"])
def test_existing_empty_label_is_a_valid_detection_negative_with_explicit_evidence(
    tmp_path: Path,
    content: bytes,
) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (labels / "frame.txt").write_bytes(content)

    result = _resolver(images, _root("labels-a", labels)).resolve(_request("frame.jpg"))

    assert result.outcome is AnnotationResolutionOutcome.VALID
    assert result.ground_truth_refs == ()
    assert result.provenance.annotation_version == YOLO_DETECTION_TXT_V1
    assert result.provenance.evidence["annotation_present"] is True
    assert result.provenance.evidence["object_count"] == 0
    assert result.provenance.evidence["label_source_id"] == "labels-a"
    assert result.evidence["annotation_present"] is True
    assert result.evidence["object_count"] == 0


def test_missing_label_is_missing_without_presence_evidence(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()

    result = _resolver(images, _root("labels-a", labels)).resolve(_request("frame.jpg"))

    assert result.outcome is AnnotationResolutionOutcome.MISSING
    assert result.ground_truth_refs is None
    assert "annotation_present" not in result.provenance.evidence
    assert "annotation_present" not in result.evidence


def test_multiple_valid_rows_are_one_valid_annotation_artifact(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (labels / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0 1 0 0\n", encoding="utf-8")

    result = _resolver(images, _root("labels-a", labels)).resolve(_request("frame.jpg"))

    assert result.outcome is AnnotationResolutionOutcome.VALID
    assert len(result.ground_truth_refs or ()) == 1
    assert result.evidence["object_count"] == 2


def test_malformed_existing_label_is_invalid_not_missing(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (labels / "frame.txt").write_text("# comment\n", encoding="utf-8")

    result = _resolver(images, _root("labels-a", labels)).resolve(_request("frame.jpg"))

    assert result.outcome is AnnotationResolutionOutcome.INVALID
    assert result.reason_code == "YOLO_LABEL_SYNTAX_INVALID"
    assert result.ground_truth_refs is None
    assert result.evidence["annotation_present"] is True
    assert result.evidence["line_number"] == 1


def test_existing_candidates_from_multiple_roots_are_ambiguous_without_precedence(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels_a = tmp_path / "labels-a"
    labels_b = tmp_path / "labels-b"
    images.mkdir()
    labels_a.mkdir()
    labels_b.mkdir()
    (labels_a / "frame.txt").write_text("# malformed but never parsed\n", encoding="utf-8")
    (labels_b / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    result = _resolver(images, _root("labels-a", labels_a), _root("labels-b", labels_b)).resolve(_request("frame.jpg"))

    assert result.outcome is AnnotationResolutionOutcome.AMBIGUOUS
    assert result.reason_code == "YOLO_LABEL_AMBIGUOUS"
    assert result.evidence["candidate_count"] == 2
    assert result.ground_truth_refs is None


def test_nested_mapping_does_not_fallback_to_a_basename_label(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (labels / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    result = _resolver(images, _root("labels-a", labels)).resolve(_request("camera/front/frame.jpg"))

    assert result.outcome is AnnotationResolutionOutcome.MISSING


@pytest.mark.parametrize("label_roots", [(), (YoloLabelRoot("", "unused"),)])
def test_invalid_yolo_root_configuration_is_rejected(tmp_path: Path, label_roots: tuple[YoloLabelRoot, ...]) -> None:
    images = tmp_path / "images"
    images.mkdir()

    with pytest.raises(DatasetValidationError):
        _resolver(images, *label_roots)


def test_missing_image_or_label_root_is_rejected_as_configuration(tmp_path: Path) -> None:
    labels = tmp_path / "labels"
    labels.mkdir()
    with pytest.raises(DatasetValidationError):
        _resolver(tmp_path / "missing-images", _root("labels", labels))

    images = tmp_path / "images"
    images.mkdir()
    with pytest.raises(DatasetValidationError):
        _resolver(images, _root("missing", tmp_path / "missing-labels"))


def test_duplicate_resolved_label_root_is_rejected(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()

    with pytest.raises(DatasetValidationError, match="duplicated"):
        _resolver(images, _root("first", labels), _root("second", labels))


def test_duplicate_label_source_identity_is_rejected(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels_a = tmp_path / "labels-a"
    labels_b = tmp_path / "labels-b"
    images.mkdir()
    labels_a.mkdir()
    labels_b.mkdir()

    with pytest.raises(DatasetValidationError, match="source_id is duplicated"):
        _resolver(images, _root("same", labels_a), _root("same", labels_b))


def test_relative_root_uri_and_relative_frame_identity_are_supported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (labels / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    result = YoloDetectionAnnotationResolver("images", (YoloLabelRoot("labels", "labels"),)).resolve(_request("frame.jpg"))

    assert result.outcome is AnnotationResolutionOutcome.VALID


@pytest.mark.parametrize("image_uri", ["../outside/frame.jpg"])
def test_image_outside_root_is_invalid_mapping(tmp_path: Path, image_uri: str) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()

    result = _resolver(images, _root("labels", labels)).resolve(_request(image_uri))

    assert result.outcome is AnnotationResolutionOutcome.INVALID
    assert result.reason_code == "YOLO_FRAME_IMAGE_OUTSIDE_IMAGE_ROOT"


def test_label_symlink_escape_is_invalid_mapping_when_supported(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    outside = tmp_path / "outside"
    images.mkdir()
    labels.mkdir()
    outside.mkdir()
    (outside / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    try:
        (labels / "frame.txt").symlink_to(outside / "frame.txt")
    except (NotImplementedError, OSError):
        pytest.skip("symlinks are unavailable in this test environment")

    result = _resolver(images, _root("labels", labels)).resolve(_request("frame.jpg"))

    assert result.outcome is AnnotationResolutionOutcome.INVALID
    assert result.reason_code == "YOLO_LABEL_CANDIDATE_OUTSIDE_LABEL_ROOT"


def test_explicit_registry_registration_is_detection_only_and_does_not_infer_model_family(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (labels / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    registry = build_annotation_resolver_registry()
    register_configured_yolo_detection_resolver(
        registry,
        image_root_uri=str(images),
        label_roots=(_root("labels", labels),),
    )

    assert registry.resolve("folder", _request("frame.jpg", model_id="detr-resnet-50")).outcome is AnnotationResolutionOutcome.VALID
    with pytest.raises(AnnotationResolverNotSupportedError, match="not registered"):
        registry.resolve("folder", _request("frame.jpg", task=PerceptionTask.DEPTH))
    with pytest.raises(AnnotationResolverNotSupportedError, match="not registered"):
        registry.resolve("folder", _request("frame.jpg", dialect="OTHER"))


def test_default_registry_does_not_register_yolo_and_model_id_does_not_change_resolution(tmp_path: Path) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (labels / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    request = _request("frame.jpg", model_id="yolo11s")

    with pytest.raises(AnnotationResolverNotSupportedError, match="not registered"):
        build_annotation_resolver_registry().resolve("folder", request)

    resolver = _resolver(images, _root("labels", labels))
    detr_result = resolver.resolve(_request("frame.jpg", model_id="detr-resnet-50"))
    yolo_result = resolver.resolve(request)

    assert detr_result.model_dump() == yolo_result.model_dump()


def test_environment_root_uri_is_explicitly_supported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    (labels / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    monkeypatch.setenv("FLEET_TEST_IMAGES", str(images))
    monkeypatch.setenv("FLEET_TEST_LABELS", str(labels))

    result = YoloDetectionAnnotationResolver(
        "${FLEET_TEST_IMAGES}",
        (YoloLabelRoot("labels", "${FLEET_TEST_LABELS}"),),
    ).resolve(_request("frame.jpg"))

    assert result.outcome is AnnotationResolutionOutcome.VALID


def test_read_failure_is_invalid_without_absolute_path_leakage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    label = labels / "frame.txt"
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    resolver = _resolver(images, _root("labels", labels))
    original_read_bytes = Path.read_bytes

    def fail_read(path: Path) -> bytes:
        if path == label.resolve():
            raise OSError("denied")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", fail_read)
    result = resolver.resolve(_request("frame.jpg"))

    assert result.outcome is AnnotationResolutionOutcome.INVALID
    assert result.reason_code == "YOLO_LABEL_READ_ERROR"
    assert str(labels.resolve()) not in result.provenance.model_dump_json()
    assert str(labels.resolve()) not in str(result.evidence)
