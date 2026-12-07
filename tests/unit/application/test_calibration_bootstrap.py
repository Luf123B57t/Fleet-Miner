from pathlib import Path
from sqlite3 import Connection

import pytest
from PIL import Image

from fleet_miner.application.calibration_bootstrap import YOLO_DETECTION_FORMAT, AnnotationBootstrapService
from fleet_miner.application.calibration_build import LIUSCalibrationBuildService
from fleet_miner.application.ports import (
    ConfiguredAnnotationSourceCommand,
    ModelConfigCommand,
    PrepareDatasetPartitionCommand,
    YoloLabelRootCommand,
)
from fleet_miner.domain.enums import AnnotationStatus, BBoxFormat, BBoxUnit, DatasetOrganization, PerceptionTask
from fleet_miner.domain.models import ArtifactReference, DetectionOutput, FrameRecord, PredictionRecord
from fleet_miner.inference.models import DetectionCapabilities, DetectionSuppressionMode
from fleet_miner.scoring.model_risk.calibration import CalibrationService, LocalCalibrationRepository
from fleet_miner.storage.database import close_database, connect_database, initialize_database
from fleet_miner.storage.repositories import DatasetPartitionRepository, DatasetRepository


def _bootstrap_case(
    tmp_path: Path,
    *,
    label_text: str | None,
    image_bytes: bytes | None = None,
) -> tuple[DatasetRepository, Connection, AnnotationBootstrapService, Path]:
    root = tmp_path / "dataset"
    labels = root / "labels"
    root.mkdir()
    labels.mkdir()
    initialize_database(tmp_path / "test.sqlite")
    connection = connect_database(tmp_path / "test.sqlite")
    repository = DatasetRepository(connection)
    repository.create_dataset("ds", "dataset", str(root))
    image = root / "frame.jpg"
    if image_bytes is None:
        Image.new("RGB", (20, 20)).save(image)
    else:
        image.write_bytes(image_bytes)
    if label_text is not None:
        (labels / "frame.txt").write_text(label_text, encoding="utf-8")
    repository.upsert_frame(FrameRecord(dataset_id="ds", frame_id="f", native_id="n", image_uri="frame.jpg"))
    return repository, connection, AnnotationBootstrapService(repository), labels


@pytest.mark.parametrize(
    ("label_text", "image_bytes", "expected"),
    [
        ("0 0.5 0.5 0.2 0.2\n", None, (True, 1, 0, 0, (0,))),
        ("", None, (True, 1, 0, 0, ())),
        (" \t\n\n", None, (True, 1, 0, 0, ())),
        (None, None, (False, 0, 1, 0, ())),
        ("0 0.5\n", None, (False, 0, 1, 1, ())),
        ("0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n", None, (True, 1, 0, 0, (0,))),
        ("0 nan 0.5 0.2 0.2\n", None, (False, 0, 1, 1, ())),
        ("0 +inf 0.5 0.2 0.2\n", None, (False, 0, 1, 1, ())),
        ("0 0.5 0.5 0 0\n", None, (True, 1, 0, 0, (0,))),
        ("0 0.5 0.5 0.2 0.2\n", b"not an image", (False, 0, 1, 1, ())),
    ],
)
def test_bootstrap_preserves_yolo_validation_and_persistence_semantics(
    tmp_path: Path,
    label_text: str | None,
    image_bytes: bytes | None,
    expected: tuple[bool, int, int, int, tuple[int, ...]],
) -> None:
    repository, connection, service, labels = _bootstrap_case(
        tmp_path,
        label_text=label_text,
        image_bytes=image_bytes,
    )
    try:
        validation = service.persist(
            "ds",
            status=AnnotationStatus.LABELED,
            annotation_format=YOLO_DETECTION_FORMAT,
            annotation_uri=str(labels),
            use_for_calibration=False,
            simulation_mode=False,
        )
        valid, labeled, unlabeled, invalid, classes = expected
        assert (
            validation.valid,
            validation.labeled_frame_count,
            validation.unlabeled_frame_count,
            validation.invalid_annotation_count,
            validation.classes,
        ) == expected
        assert validation.annotation_status is AnnotationStatus.LABELED
        assert validation.annotation_format == YOLO_DETECTION_FORMAT
        assert validation.annotation_uri == str(labels.resolve())
        if valid:
            assert validation.remediation is None
        else:
            assert validation.remediation == "Không tìm thấy đủ annotation YOLO hợp lệ cho các frame đã index."
        assert validation.payload() == {
            "valid": valid,
            "annotation_status": AnnotationStatus.LABELED.value,
            "annotation_format": YOLO_DETECTION_FORMAT,
            "annotation_uri": str(labels.resolve()),
            "total_frame_count": 1,
            "labeled_frame_count": labeled,
            "unlabeled_frame_count": unlabeled,
            "invalid_annotation_count": invalid,
            "classes": list(classes),
            "remediation": validation.remediation,
        }
        persisted = repository.get_annotation_source("ds")
        assert persisted is not None
        assert persisted["validation"] == validation.payload()
        assert persisted["annotation_format"] == YOLO_DETECTION_FORMAT
        assert persisted["annotation_uri"] == str(labels.resolve())
    finally:
        close_database(connection)



def test_prepare_partition_normalizes_folder_transport_source_type(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    label_root = tmp_path / "labels"
    image_root.mkdir()
    label_root.mkdir()
    for name in ("labeled.jpg", "unlabeled.jpg"):
        Image.new("RGB", (20, 20)).save(image_root / name)
    (label_root / "labeled.txt").write_text("", encoding="utf-8")

    initialize_database(tmp_path / "test.sqlite")
    connection = connect_database(tmp_path / "test.sqlite")
    try:
        datasets = DatasetRepository(connection)
        datasets.create_dataset("folder-ds", "folder", str(image_root), dataset_type="FOLDER")
        datasets.upsert_frame(FrameRecord(dataset_id="folder-ds", frame_id="labeled", native_id="labeled", image_uri=str(image_root / "labeled.jpg")))
        datasets.upsert_frame(FrameRecord(dataset_id="folder-ds", frame_id="unlabeled", native_id="unlabeled", image_uri=str(image_root / "unlabeled.jpg")))
        service = AnnotationBootstrapService(datasets, DatasetPartitionRepository(connection))

        partition = service.prepare_partition(PrepareDatasetPartitionCommand(
            current_dataset_id="folder-ds",
            perception_task=PerceptionTask.DETECTION,
            organization=DatasetOrganization.MIXED,
            annotation_source=ConfiguredAnnotationSourceCommand(
                source_type="folder",
                annotation_dialect=YOLO_DETECTION_FORMAT,
                image_root_uri=str(image_root),
                yolo_label_roots=(YoloLabelRootCommand("labels", str(label_root)),),
            ),
        ))

        assert partition.labeled_frame_ids == ("labeled",)
        assert partition.unlabeled_frame_ids == ("unlabeled",)
    finally:
        close_database(connection)


def test_prepare_partition_auto_detects_folder_yolo_without_annotation_source(tmp_path: Path) -> None:
    root = tmp_path / "dataset"; images = root / "images"; labels = root / "labels"
    images.mkdir(parents=True); labels.mkdir()
    for name in ("a", "b"):
        image = images / f"{name}.jpg"; Image.new("RGB", (20, 20)).save(image)
        if name == "a":
            (labels / f"{name}.txt").write_text("", encoding="utf-8")
    initialize_database(tmp_path / "test.sqlite")
    connection = connect_database(tmp_path / "test.sqlite")
    try:
        datasets = DatasetRepository(connection)
        datasets.create_dataset("folder-auto", "dataset", str(root), dataset_type="FOLDER")
        for name in ("a", "b"):
            datasets.upsert_frame(FrameRecord(dataset_id="folder-auto", frame_id=name, native_id=f"images/{name}.jpg", image_uri=str(images / f"{name}.jpg")))
        partition = AnnotationBootstrapService(datasets, DatasetPartitionRepository(connection)).prepare_partition(PrepareDatasetPartitionCommand(current_dataset_id="folder-auto", perception_task=PerceptionTask.DETECTION, organization=DatasetOrganization.MIXED))
        assert partition.labeled_frame_ids == ("a",)
        assert partition.unlabeled_frame_ids == ("b",)
    finally:
        close_database(connection)


def test_prepare_partition_preserves_empty_yolo_ground_truth_after_reload_and_reprepare(tmp_path: Path) -> None:
    root = tmp_path / "dataset"; images = root / "images"; labels = root / "labels"
    images.mkdir(parents=True); labels.mkdir()
    for name in ("positive", "negative", "unlabeled"):
        Image.new("RGB", (20, 20)).save(images / f"{name}.jpg")
    (labels / "positive.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (labels / "negative.txt").write_text("", encoding="utf-8")
    database_path = tmp_path / "test.sqlite"
    initialize_database(database_path)
    connection = connect_database(database_path)
    command = PrepareDatasetPartitionCommand(
        current_dataset_id="folder-auto", perception_task=PerceptionTask.DETECTION, organization=DatasetOrganization.MIXED,
    )
    try:
        datasets = DatasetRepository(connection)
        datasets.create_dataset("folder-auto", "dataset", str(root), dataset_type="FOLDER")
        for name in ("positive", "negative", "unlabeled"):
            datasets.upsert_frame(FrameRecord(
                dataset_id="folder-auto", frame_id=name, native_id=f"images/{name}.jpg", image_uri=str(images / f"{name}.jpg"),
            ))
        first = AnnotationBootstrapService(datasets, DatasetPartitionRepository(connection)).prepare_partition(command)
        assert (first.labeled_frame_ids, first.unlabeled_frame_ids) == (("negative", "positive"), ("unlabeled",))
        persisted = {frame.frame_id: frame for frame in datasets.list_frame_records("folder-auto")}
        assert len(persisted["positive"].ground_truth_refs[PerceptionTask.DETECTION]) == 1
        assert persisted["negative"].ground_truth_refs[PerceptionTask.DETECTION] == ()
        assert PerceptionTask.DETECTION not in (persisted["unlabeled"].ground_truth_refs or {})
    finally:
        close_database(connection)

    connection = connect_database(database_path)
    try:
        service = AnnotationBootstrapService(DatasetRepository(connection), DatasetPartitionRepository(connection))
        second = service.prepare_partition(command)
        third = service.prepare_partition(command)
        assert (second.labeled_frame_ids, second.unlabeled_frame_ids) == (("negative", "positive"), ("unlabeled",))
        assert (third.labeled_frame_ids, third.unlabeled_frame_ids) == (("negative", "positive"), ("unlabeled",))
    finally:
        close_database(connection)


def test_prepare_partition_auto_detects_manifest_depth_uri_without_annotation_source(tmp_path: Path) -> None:
    root = tmp_path / "manifest"; root.mkdir()
    image = root / "a.jpg"; Image.new("RGB", (3, 2)).save(image)
    labels = root / "labels"; labels.mkdir()
    import numpy as np
    np.save(labels / "a.npy", np.ones((2, 3), dtype=np.float32))
    initialize_database(tmp_path / "test.sqlite")
    connection = connect_database(tmp_path / "test.sqlite")
    try:
        datasets = DatasetRepository(connection)
        datasets.create_dataset("manifest-auto", "manifest", str(root), dataset_type="MANIFEST_JSONL")
        datasets.upsert_frame(FrameRecord(dataset_id="manifest-auto", frame_id="a", native_id="a", image_uri="a.jpg", metadata={"_fleet_miner_annotation_candidates": {"depth_uri": "labels/a.npy"}}))
        datasets.upsert_frame(FrameRecord(dataset_id="manifest-auto", frame_id="b", native_id="b", image_uri="a.jpg", metadata={"_fleet_miner_annotation_candidates": {}}))
        partition = AnnotationBootstrapService(datasets, DatasetPartitionRepository(connection)).prepare_partition(PrepareDatasetPartitionCommand(current_dataset_id="manifest-auto", perception_task=PerceptionTask.DEPTH, organization=DatasetOrganization.MIXED))
        assert partition.labeled_frame_ids == ("a",)
        assert partition.unlabeled_frame_ids == ("b",)
    finally:
        close_database(connection)


def test_prepare_partition_rejects_saved_ground_truth_for_another_task(tmp_path: Path) -> None:
    initialize_database(tmp_path / "test.sqlite")
    connection = connect_database(tmp_path / "test.sqlite")
    try:
        datasets = DatasetRepository(connection)
        datasets.create_dataset("depth24", "depth", str(tmp_path), dataset_type="FOLDER")
        datasets.upsert_frame(FrameRecord(
            dataset_id="depth24", frame_id="depth-frame", native_id="depth-frame", image_uri="images/depth-frame.jpg",
            ground_truth_refs={
                PerceptionTask.DEPTH: (ArtifactReference(uri="labels/depth-frame.npy", artifact_type="depth_ground_truth"),),
            },
        ))

        with pytest.raises(ValueError, match="tác vụ depth.*segmentation"):
            AnnotationBootstrapService(datasets, DatasetPartitionRepository(connection)).prepare_partition(
                PrepareDatasetPartitionCommand(
                    current_dataset_id="depth24", perception_task=PerceptionTask.SEGMENTATION,
                    organization=DatasetOrganization.MIXED,
                )
            )
    finally:
        close_database(connection)


def test_prepare_partition_blocks_mixed_native_formats(tmp_path: Path) -> None:
    root = tmp_path / "mixed"; images = root / "images"; labels = root / "labels"
    images.mkdir(parents=True); labels.mkdir()
    Image.new("RGB", (2, 2)).save(images / "a.jpg"); Image.new("RGB", (2, 2)).save(images / "b.jpg")
    import numpy as np
    np.save(labels / "a.npy", np.ones((2, 2), dtype=np.float32)); (labels / "b.pfm").write_bytes(b"Pf\n2 2\n-1.0\n" + b"\x00" * 16)
    initialize_database(tmp_path / "test.sqlite"); connection = connect_database(tmp_path / "test.sqlite")
    try:
        datasets = DatasetRepository(connection); datasets.create_dataset("mixed", "dataset", str(root), dataset_type="FOLDER")
        for name in ("a", "b"):
            datasets.upsert_frame(FrameRecord(dataset_id="mixed", frame_id=name, native_id=f"images/{name}.jpg", image_uri=str(images / f"{name}.jpg")))
        with pytest.raises(ValueError, match="MIXED_ANNOTATION_FORMATS"):
            AnnotationBootstrapService(datasets, DatasetPartitionRepository(connection)).prepare_partition(PrepareDatasetPartitionCommand(current_dataset_id="mixed", perception_task=PerceptionTask.DEPTH, organization=DatasetOrganization.MIXED))
    finally:
        close_database(connection)

def test_validates_yolo_labels_and_creates_non_overlapping_simulation_split(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    labels = root / "labels"
    root.mkdir()
    labels.mkdir()
    initialize_database(tmp_path / "test.sqlite")
    connection = connect_database(tmp_path / "test.sqlite")
    try:
        repository = DatasetRepository(connection)
        repository.create_dataset("ds", "dataset", str(root))
        for index in range(4):
            image = root / f"frame-{index}.jpg"
            Image.new("RGB", (20, 20)).save(image)
            (labels / f"frame-{index}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            repository.upsert_frame(FrameRecord(dataset_id="ds", frame_id=f"f-{index}", native_id=f"n-{index}", image_uri=image.relative_to(root).as_posix()))
        service = AnnotationBootstrapService(repository)
        validation = service.persist("ds", status=AnnotationStatus.LABELED, annotation_format=YOLO_DETECTION_FORMAT,
                                     annotation_uri=str(labels), use_for_calibration=True, simulation_mode=True)
        assert validation.valid and validation.labeled_frame_count == 4
        split = service.plan_split("ds", seed=42, top_k=2)
        assert split.feasible and not set(split.calibration_frame_ids).intersection(split.mining_frame_ids)
        assert len(split.calibration_frame_ids) == 2 and len(split.mining_frame_ids) == 2
    finally:
        close_database(connection)


def test_builds_lius_only_from_detector_output_and_yolo_ground_truth(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    labels = root / "labels"
    root.mkdir()
    labels.mkdir()
    initialize_database(tmp_path / "test.sqlite")
    connection = connect_database(tmp_path / "test.sqlite")
    try:
        repository = DatasetRepository(connection)
        repository.create_dataset("ds", "dataset", str(root))
        for index in range(4):
            image = root / f"frame-{index}.jpg"
            Image.new("RGB", (100, 100)).save(image)
            (labels / f"frame-{index}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            repository.upsert_frame(FrameRecord(dataset_id="ds", frame_id=f"f-{index}", native_id=f"n-{index}", image_uri=image.relative_to(root).as_posix()))
        bootstrap = AnnotationBootstrapService(repository)
        bootstrap.persist("ds", status=AnnotationStatus.LABELED, annotation_format=YOLO_DETECTION_FORMAT,
                          annotation_uri=str(labels), use_for_calibration=True, simulation_mode=True)
        split = bootstrap.plan_split("ds", seed=42, top_k=2)

        class Adapter:
            capabilities = DetectionCapabilities(DetectionSuppressionMode.NMS_BASED, True, False, False)
            metadata = type("Metadata", (), {"config_hash": "actual-model-config"})()
            last_pre_nms_proposals = (((40.0, 40.0, 60.0, 60.0), 0.9), ((0.0, 0.0, 10.0, 10.0), 0.8))
            def predict(self, frame: FrameRecord) -> DetectionOutput:
                return DetectionOutput(task_type=PerceptionTask.DETECTION, instances=[
                    PredictionRecord(class_id=0, class_name="car", confidence=0.9, bbox=(40, 40, 60, 60), bbox_format=BBoxFormat.XYXY, bbox_unit=BBoxUnit.PIXEL),
                    PredictionRecord(class_id=0, class_name="car", confidence=0.8, bbox=(0, 0, 10, 10), bbox_format=BBoxFormat.XYXY, bbox_unit=BBoxUnit.PIXEL),
                ])

        service = LIUSCalibrationBuildService(
            datasets=repository, perception_provider=type("Provider", (), {"resolve": lambda _self, _model: Adapter()})(),
            calibration_service=CalibrationService(LocalCalibrationRepository(tmp_path / "calibration")),
        )
        result = service.build(dataset_id="ds", split_id=split.split_id, model=ModelConfigCommand(
            model_version="v11", device="CPU", batch_size=1, perception_task=PerceptionTask.DETECTION,
            model_id="yolo11s", model_family="YOLO", checkpoint_ref="/models/yolo11s.pt", confidence_threshold=0.25,
        ))
        assert result["fitted_class_ids"] == [0]
        assert (tmp_path / "calibration" / f"{result['artifact_id']}.json").is_file()
        assert repository.get_calibration_build(str(result["build_id"]))["status"] == "success"
    finally:
        close_database(connection)
