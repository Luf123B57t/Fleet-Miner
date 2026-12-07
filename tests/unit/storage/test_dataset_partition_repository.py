from pathlib import Path

import pytest

from fleet_miner.domain.enums import AnnotationResolutionOutcome, DatasetOrganization, PerceptionTask
from fleet_miner.domain.models import (
    AnnotationProvenance,
    AnnotationResolutionResult,
    DatasetPartition,
    FrameRecord,
)
from fleet_miner.storage.database import close_database, connect_database, initialize_database
from fleet_miner.storage.repositories import DatasetPartitionRepository, DatasetRepository, StorageConflictError


def _partition() -> DatasetPartition:
    return DatasetPartition(
        perception_task=PerceptionTask.DETECTION,
        organization=DatasetOrganization.MIXED,
        current_dataset_id="dataset",
        labeled_frame_ids=("labeled",),
        unlabeled_frame_ids=("unlabeled",),
        annotation_provenance=AnnotationProvenance(source_kind="folder", annotation_version="YOLO_DETECTION_TXT_V1"),
    )


def _evidence() -> dict[str, AnnotationResolutionResult]:
    provenance = AnnotationProvenance(source_kind="yolo_detection_txt", annotation_version="YOLO_DETECTION_TXT_V1")
    return {
        "labeled": AnnotationResolutionResult(
            outcome=AnnotationResolutionOutcome.VALID,
            ground_truth_refs=(),
            provenance=provenance,
            evidence={"annotation_present": True, "object_count": 0},
        ),
        "unlabeled": AnnotationResolutionResult(
            outcome=AnnotationResolutionOutcome.MISSING,
            provenance=provenance,
            evidence={"annotation_present": False},
        ),
    }


def test_partition_round_trips_and_keeps_valid_negative_evidence(tmp_path: Path) -> None:
    database_path = tmp_path / "partitions.sqlite"
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        datasets = DatasetRepository(connection)
        datasets.create_dataset("dataset", "Dataset", "file:///dataset", dataset_type="folder")
        datasets.upsert_frame(FrameRecord(dataset_id="dataset", frame_id="labeled", native_id="l", image_uri="l.jpg"))
        datasets.upsert_frame(FrameRecord(dataset_id="dataset", frame_id="unlabeled", native_id="u", image_uri="u.jpg"))
        datasets.apply_resolved_ground_truth("dataset", "labeled", PerceptionTask.DETECTION, ())
        partition = _partition()
        repository = DatasetPartitionRepository(connection)
        repository.save(partition, annotation_config={"source_type": "folder"}, production_eligible=True, evidence=_evidence())
        repository.save(partition, annotation_config={"source_type": "folder"}, production_eligible=True, evidence=_evidence())
    finally:
        close_database(connection)

    connection = connect_database(database_path)
    try:
        repository = DatasetPartitionRepository(connection)
        restored = repository.get(partition.partition_id)
        assert restored == partition
        assert repository.get_evidence(partition.partition_id)["labeled"]["outcome"] == "VALID"
        assert DatasetRepository(connection).get_frame_record("dataset", "labeled").ground_truth_refs[PerceptionTask.DETECTION] == ()
        with pytest.raises(StorageConflictError):
            repository.save(partition, annotation_config={"source_type": "changed"}, production_eligible=True, evidence=_evidence())
    finally:
        close_database(connection)
