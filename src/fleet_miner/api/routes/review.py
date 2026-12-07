"""Real read-only Review transport and decision mutation."""

from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response

from fleet_miner.api.dependencies import (
    get_actor_id,
    get_actor_role,
    get_review_service,
    get_selection_comparison_service,
    require_actor_role,
)
from fleet_miner.api.schemas import (
    ReviewCandidateDetailResponse,
    ReviewCandidatePageResponse,
    ReviewCandidateResponse,
    ReviewDecisionRequest,
    ReviewDecisionResponse,
    ReviewSummaryResponse,
    SelectionComparisonRequest,
    SelectionComparisonResponse,
)
from fleet_miner.application.review import ReviewDataError, ReviewService
from fleet_miner.application.selection_comparison import (
    SelectionComparisonError,
    SelectionComparisonService,
    SelectionComparisonUnavailableError,
)
from fleet_miner.application.review_artifacts import (
    ReviewArtifactMalformedError,
    ReviewArtifactUnavailableError,
)
from fleet_miner.storage.repositories import (
    StorageConflictError,
    StorageLockedError,
    StorageNotFoundError,
    StorageValidationError,
)

router = APIRouter(prefix="/api/runs", tags=["review"])
IdempotencyKey = Annotated[str, Header(alias="Idempotency-Key", min_length=1)]


def _raise_review_error(error: Exception) -> None:
    if isinstance(error, StorageNotFoundError):
        raise HTTPException(status_code=404, detail=str(error)) from error
    if isinstance(error, StorageLockedError):
        raise HTTPException(status_code=423, detail=str(error)) from error
    if isinstance(error, StorageConflictError):
        raise HTTPException(status_code=409, detail=str(error)) from error
    if isinstance(error, StorageValidationError):
        raise HTTPException(status_code=422, detail=str(error)) from error
    if isinstance(error, ReviewDataError):
        raise HTTPException(status_code=409, detail=str(error)) from error
    if isinstance(error, SelectionComparisonUnavailableError):
        raise HTTPException(status_code=409, detail=str(error)) from error
    if isinstance(error, SelectionComparisonError):
        raise HTTPException(status_code=422, detail=str(error)) from error
    if isinstance(error, ReviewArtifactUnavailableError):
        raise HTTPException(status_code=404, detail="review artifact is unavailable") from error
    if isinstance(error, ReviewArtifactMalformedError):
        raise HTTPException(status_code=409, detail="review artifact is malformed") from error
    raise error


@router.get("/{run_id}/review", response_model=ReviewSummaryResponse, operation_id="getReviewSummary")
def get_review_summary(
    run_id: str,
    service: Annotated[ReviewService, Depends(get_review_service)],
    _: Annotated[str, Depends(get_actor_id)],
) -> ReviewSummaryResponse:
    try:
        return ReviewSummaryResponse.from_snapshot(service.get_summary(run_id))
    except Exception as error:
        _raise_review_error(error)
        raise AssertionError("unreachable")


@router.post(
    "/{run_id}/review/comparisons",
    response_model=SelectionComparisonResponse,
    operation_id="compareRandomSelection",
)
def compare_random_selection(
    run_id: str,
    request: SelectionComparisonRequest,
    service: Annotated[SelectionComparisonService, Depends(get_selection_comparison_service)],
    _: Annotated[str, Depends(get_actor_id)],
) -> SelectionComparisonResponse:
    try:
        return SelectionComparisonResponse.from_result(
            service.compare(run_id, request.target_strategy)
        )
    except Exception as error:
        _raise_review_error(error)
        raise AssertionError("unreachable")


@router.get(
    "/{run_id}/review/candidates",
    response_model=ReviewCandidatePageResponse,
    operation_id="listReviewCandidates",
)
def list_review_candidates(
    run_id: str,
    service: Annotated[ReviewService, Depends(get_review_service)],
    _: Annotated[str, Depends(get_actor_id)],
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=100),
    decision: str | None = Query(default=None, pattern="^(APPROVE|REJECT|PENDING)$"),
) -> ReviewCandidatePageResponse:
    try:
        total, candidates = service.list_candidates(run_id, offset=offset, limit=limit, decision=decision)
        return ReviewCandidatePageResponse(
            run_id=run_id,
            offset=offset,
            limit=limit,
            total=total,
            candidates=[ReviewCandidateResponse.from_snapshot(item) for item in candidates],
        )
    except Exception as error:
        _raise_review_error(error)
        raise AssertionError("unreachable")


@router.get(
    "/{run_id}/review/candidates/{frame_id}",
    response_model=ReviewCandidateDetailResponse,
    operation_id="getReviewCandidate",
)
def get_review_candidate(
    run_id: str,
    frame_id: str,
    service: Annotated[ReviewService, Depends(get_review_service)],
    dataset_id: str = Query(..., min_length=1),
    _: str = Depends(get_actor_id),
) -> ReviewCandidateDetailResponse:
    try:
        return ReviewCandidateDetailResponse.from_snapshot(
            service.get_candidate_detail(run_id, dataset_id, frame_id)
        )
    except Exception as error:
        _raise_review_error(error)
        raise AssertionError("unreachable")


@router.get(
    "/{run_id}/review/candidates/{frame_id}/artifacts/{artifact_type}",
    operation_id="getReviewArtifact",
)
def get_review_artifact(
    run_id: str,
    frame_id: str,
    artifact_type: str,
    service: Annotated[ReviewService, Depends(get_review_service)],
    dataset_id: str = Query(..., min_length=1),
    _: str = Depends(get_actor_id),
) -> Response:
    try:
        content, media_type = service.render_artifact(
            run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, artifact_type=artifact_type
        )
        return Response(content=content, media_type=media_type)
    except Exception as error:
        _raise_review_error(error)
        raise AssertionError("unreachable")


@router.put(
    "/{run_id}/review/candidates/{frame_id}/decision",
    response_model=ReviewDecisionResponse,
    operation_id="saveReviewDecision",
)
def save_review_decision(
    run_id: str,
    frame_id: str,
    request: ReviewDecisionRequest,
    service: Annotated[ReviewService, Depends(get_review_service)],
    idempotency_key: IdempotencyKey,
    dataset_id: str = Query(..., min_length=1),
    actor_id: str = Depends(get_actor_id),
    actor_role: str = Depends(get_actor_role),
) -> ReviewDecisionResponse:
    require_actor_role(actor_role, "LABELING_MANAGER")
    try:
        return ReviewDecisionResponse.from_snapshot(
            service.save_decision(
                run_id=run_id,
                dataset_id=dataset_id,
                frame_id=frame_id,
                actor_id=actor_id,
                idempotency_key=idempotency_key,
                command=request.to_command(),
            )
        )
    except Exception as error:
        _raise_review_error(error)
        raise AssertionError("unreachable")
