"""Resolver for already-canonical FrameRecord ground-truth references."""

from __future__ import annotations

from fleet_miner.domain.enums import AnnotationResolutionOutcome
from fleet_miner.domain.models import (
    AnnotationProvenance,
    AnnotationResolutionRequest,
    AnnotationResolutionResult,
)

CANONICAL_GROUND_TRUTH_REFS_V1 = "CANONICAL_FRAME_GROUND_TRUTH_REFS_V1"


class CanonicalReferenceAnnotationResolver:
    """Classify only evidence already carried by a canonical FrameRecord."""

    def resolve(self, request: AnnotationResolutionRequest) -> AnnotationResolutionResult:
        if request.annotation_dialect != CANONICAL_GROUND_TRUTH_REFS_V1:
            raise ValueError("canonical reference resolver requires its explicit annotation dialect")

        frame = request.frame
        task = request.perception_task
        provenance = AnnotationProvenance(
            source_kind="canonical_frame_ground_truth_refs",
            source_ref=f"frame:{frame.frame_id}",
            evidence={
                "annotation_dialect": CANONICAL_GROUND_TRUTH_REFS_V1,
                "frame_id": frame.frame_id,
            },
        )
        if frame.task_capabilities is not None and task not in frame.task_capabilities:
            return AnnotationResolutionResult(
                outcome=AnnotationResolutionOutcome.INVALID,
                provenance=provenance,
                reason_code="TASK_CAPABILITY_MISMATCH",
                evidence={"requested_task": task.value, "frame_id": frame.frame_id},
            )

        refs = None if frame.ground_truth_refs is None else frame.ground_truth_refs.get(task)
        if refs is None:
            return AnnotationResolutionResult(
                outcome=AnnotationResolutionOutcome.MISSING,
                provenance=provenance,
                evidence={"requested_task": task.value, "frame_id": frame.frame_id},
            )
        return AnnotationResolutionResult(
            outcome=AnnotationResolutionOutcome.VALID,
            ground_truth_refs=refs,
            provenance=provenance,
            evidence={
                "requested_task": task.value,
                "frame_id": frame.frame_id,
                "reference_count": len(refs),
            },
        )
