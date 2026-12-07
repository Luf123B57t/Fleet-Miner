import pytest
from pydantic import ValidationError

from fleet_miner.application.ports import AnnotationResolverPort
from fleet_miner.domain.enums import AnnotationResolutionOutcome, DatasetOrganization, PerceptionTask
from fleet_miner.domain.models import (
    AnnotationProvenance,
    AnnotationResolutionRequest,
    AnnotationResolutionResult,
    ArtifactReference,
    DatasetPartition,
    FrameRecord,
)


def _frame() -> FrameRecord:
    return FrameRecord(
        dataset_id="dataset-current",
        frame_id="frame-1",
        native_id="native-1",
        image_uri="images/frame-1.jpg",
        task_capabilities=(PerceptionTask.DETECTION,),
    )


def _provenance() -> AnnotationProvenance:
    return AnnotationProvenance(
        source_kind="manifest",
        source_ref="annotations/v1.json",
        annotation_version="v1",
        checksum="abc123",
    )


def _partition(**overrides: object) -> DatasetPartition:
    values: dict[str, object] = {
        "perception_task": PerceptionTask.DETECTION,
        "organization": DatasetOrganization.MIXED,
        "current_dataset_id": "dataset-current",
        "labeled_frame_ids": ("frame-l-2", "frame-l-1"),
        "unlabeled_frame_ids": ("frame-u-2", "frame-u-1"),
        "annotation_provenance": _provenance(),
    }
    values.update(overrides)
    return DatasetPartition(**values)


def test_annotation_resolution_outcomes_are_frozen() -> None:
    assert [outcome.value for outcome in AnnotationResolutionOutcome] == [
        "VALID",
        "MISSING",
        "INVALID",
        "AMBIGUOUS",
    ]


def test_valid_resolution_carries_canonical_refs() -> None:
    result = AnnotationResolutionResult(
        outcome=AnnotationResolutionOutcome.VALID,
        ground_truth_refs=(ArtifactReference(uri="gt://frame-1", artifact_type="annotation"),),
        provenance=_provenance(),
    )

    assert result.ground_truth_refs[0].uri == "gt://frame-1"


def test_valid_negative_detection_is_representable_without_a_native_parser() -> None:
    request = AnnotationResolutionRequest(frame=_frame(), perception_task=PerceptionTask.DETECTION)
    result = AnnotationResolutionResult(outcome=AnnotationResolutionOutcome.VALID, provenance=_provenance())

    assert request.frame.frame_id == "frame-1"
    assert result.ground_truth_refs == ()


def test_missing_resolution_never_fabricates_ground_truth() -> None:
    result = AnnotationResolutionResult(
        outcome=AnnotationResolutionOutcome.MISSING,
        provenance=_provenance(),
    )

    assert result.ground_truth_refs is None
    with pytest.raises(ValidationError, match="missing annotation resolution"):
        AnnotationResolutionResult(
            outcome=AnnotationResolutionOutcome.MISSING,
            ground_truth_refs=(),
        )


@pytest.mark.parametrize("outcome", [AnnotationResolutionOutcome.INVALID, AnnotationResolutionOutcome.AMBIGUOUS])
def test_invalid_and_ambiguous_resolutions_require_structured_reason_code(
    outcome: AnnotationResolutionOutcome,
) -> None:
    result = AnnotationResolutionResult(outcome=outcome, reason_code="GT_SCHEMA_MISMATCH", evidence={"field": "labels"})

    assert result.reason_code == "GT_SCHEMA_MISMATCH"
    with pytest.raises(ValidationError, match="requires reason_code"):
        AnnotationResolutionResult(outcome=outcome)


def test_annotation_resolver_port_is_transport_and_parser_agnostic() -> None:
    class Resolver:
        def resolve(self, request: AnnotationResolutionRequest) -> AnnotationResolutionResult:
            return AnnotationResolutionResult(outcome=AnnotationResolutionOutcome.MISSING)

    resolver: AnnotationResolverPort = Resolver()
    assert resolver.resolve(AnnotationResolutionRequest(frame=_frame(), perception_task=PerceptionTask.DETECTION)).outcome is AnnotationResolutionOutcome.MISSING


def test_mixed_partition_canonicalizes_order_and_derives_identity() -> None:
    first = _partition()
    second = _partition(labeled_frame_ids=("frame-l-1", "frame-l-2"), unlabeled_frame_ids=("frame-u-1", "frame-u-2"))

    assert first.labeled_frame_ids == ("frame-l-1", "frame-l-2")
    assert first.unlabeled_frame_ids == ("frame-u-1", "frame-u-2")
    assert first.partition_hash == second.partition_hash
    assert first.partition_id == second.partition_id


def test_separate_partition_requires_and_retains_distinct_labeled_source() -> None:
    partition = _partition(
        organization=DatasetOrganization.SEPARATE,
        labeled_source_dataset_id="dataset-labeled",
    )

    assert partition.labeled_source_dataset_id == "dataset-labeled"


@pytest.mark.parametrize(
    "overrides",
    [
        {"labeled_frame_ids": ()},
        {"unlabeled_frame_ids": ()},
        {"labeled_frame_ids": ("frame-l-1", "frame-l-1")},
        {"unlabeled_frame_ids": ("frame-u-1", "frame-u-1")},
        {"unlabeled_frame_ids": ("frame-u-1", "frame-l-1")},
        {"labeled_source_dataset_id": "dataset-labeled"},
        {"organization": DatasetOrganization.SEPARATE},
        {"organization": DatasetOrganization.SEPARATE, "labeled_source_dataset_id": "dataset-current"},
    ],
)
def test_partition_rejects_empty_duplicate_overlap_and_invalid_source_shapes(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _partition(**overrides)


def test_partition_has_no_known_reference_or_calibration_split_fields() -> None:
    fields = DatasetPartition.model_fields

    assert "known_reference" not in fields
    assert "reference_set_ref" not in fields
    assert "calibration_split" not in fields
