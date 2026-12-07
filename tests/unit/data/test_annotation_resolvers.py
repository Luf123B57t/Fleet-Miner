import pytest

from fleet_miner.data.annotations import (
    CANONICAL_GROUND_TRUTH_REFS_V1,
    AnnotationResolverKey,
    build_annotation_resolver_registry,
)
from fleet_miner.data.errors import AnnotationResolverNotSupportedError
from fleet_miner.domain.enums import AnnotationResolutionOutcome, PerceptionTask
from fleet_miner.domain.models import (
    AnnotationResolutionRequest,
    ArtifactReference,
    FrameRecord,
)


def _request(
    task: PerceptionTask,
    *,
    capabilities: tuple[PerceptionTask, ...] | None = None,
    ground_truth_refs: dict[PerceptionTask, tuple[ArtifactReference, ...]] | None = None,
) -> AnnotationResolutionRequest:
    return AnnotationResolutionRequest(
        frame=FrameRecord(
            dataset_id="dataset-1",
            frame_id="frame-1",
            native_id="native-1",
            image_uri="frames/one.png",
            task_capabilities=capabilities,
            ground_truth_refs=ground_truth_refs,
        ),
        perception_task=task,
        annotation_dialect=CANONICAL_GROUND_TRUTH_REFS_V1,
    )


def _ref(uri: str = "labels/one.png", artifact_type: str = "semantic_mask") -> ArtifactReference:
    return ArtifactReference(uri=uri, artifact_type=artifact_type, format="png")


def test_registry_uses_only_exact_source_task_and_dialect_key() -> None:
    registry = build_annotation_resolver_registry()
    request = _request(
        PerceptionTask.SEGMENTATION,
        capabilities=(PerceptionTask.SEGMENTATION,),
        ground_truth_refs={PerceptionTask.SEGMENTATION: (_ref(),)},
    )

    assert registry.resolve("canonical_manifest", request).outcome is AnnotationResolutionOutcome.VALID
    with pytest.raises(AnnotationResolverNotSupportedError, match="not registered"):
        registry.resolve("folder", request)
    with pytest.raises(AnnotationResolverNotSupportedError, match="not registered"):
        registry.resolve("kitti_depth", request)


@pytest.mark.parametrize("source_type", ["nuscenes", "bdd100k", "waymo_open"])
def test_unimplemented_built_in_source_is_a_selection_error_not_invalid_annotation(source_type: str) -> None:
    with pytest.raises(AnnotationResolverNotSupportedError, match="not registered"):
        build_annotation_resolver_registry().resolve(source_type, _request(PerceptionTask.DETECTION))


def test_canonical_non_empty_compatible_references_are_valid_with_deterministic_provenance() -> None:
    request = _request(
        PerceptionTask.DEPTH,
        capabilities=(PerceptionTask.DEPTH,),
        ground_truth_refs={PerceptionTask.DEPTH: (_ref("ground_truth/one.png", "depth_ground_truth"),)},
    )

    result = build_annotation_resolver_registry().resolve("kitti_depth", request)

    assert result.outcome is AnnotationResolutionOutcome.VALID
    assert result.ground_truth_refs[0].uri == "ground_truth/one.png"
    assert result.provenance.source_kind == "canonical_frame_ground_truth_refs"
    assert result.provenance.evidence["annotation_dialect"] == CANONICAL_GROUND_TRUTH_REFS_V1
    assert result.evidence["reference_count"] == 1


@pytest.mark.parametrize("task", list(PerceptionTask))
def test_absent_canonical_references_are_missing_but_empty_references_are_valid(task: PerceptionTask) -> None:
    registry = build_annotation_resolver_registry()
    source_type = "kitti_depth" if task is PerceptionTask.DEPTH else "canonical_manifest"
    absent = _request(task, capabilities=(task,))
    empty = _request(task, capabilities=(task,), ground_truth_refs={task: ()})

    assert registry.resolve(source_type, absent).outcome is AnnotationResolutionOutcome.MISSING
    empty_result = registry.resolve(source_type, empty)
    assert empty_result.outcome is AnnotationResolutionOutcome.VALID
    assert empty_result.ground_truth_refs == ()
    assert empty_result.evidence["reference_count"] == 0


def test_references_for_another_task_are_not_annotation_evidence_for_the_requested_task() -> None:
    request = _request(
        PerceptionTask.DETECTION,
        capabilities=(PerceptionTask.DETECTION,),
        ground_truth_refs={PerceptionTask.SEGMENTATION: (_ref(),)},
    )

    result = build_annotation_resolver_registry().resolve("canonical_manifest", request)

    assert result.outcome is AnnotationResolutionOutcome.MISSING


def test_task_capability_conflict_is_invalid_annotation_evidence() -> None:
    request = _request(
        PerceptionTask.SEGMENTATION,
        capabilities=(PerceptionTask.DETECTION,),
        ground_truth_refs={PerceptionTask.SEGMENTATION: (_ref(),)},
    )

    result = build_annotation_resolver_registry().resolve("canonical_manifest", request)

    assert result.outcome is AnnotationResolutionOutcome.INVALID
    assert result.reason_code == "TASK_CAPABILITY_MISMATCH"


def test_registry_requires_explicit_dialect_and_does_not_fallback() -> None:
    request = _request(PerceptionTask.DETECTION).model_copy(update={"annotation_dialect": None})

    with pytest.raises(AnnotationResolverNotSupportedError, match="explicit annotation dialect"):
        build_annotation_resolver_registry().resolve("canonical_manifest", request)


def test_duplicate_registration_is_rejected() -> None:
    registry = build_annotation_resolver_registry()
    key = AnnotationResolverKey(
        "canonical_manifest",
        PerceptionTask.DETECTION,
        CANONICAL_GROUND_TRUTH_REFS_V1,
    )

    with pytest.raises(ValueError, match="already registered"):
        registry.register(key, object())  # type: ignore[arg-type]
