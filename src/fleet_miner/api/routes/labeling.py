"""Labeling provider, push, and annotation synchronization routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException

from fleet_miner.api.dependencies import get_actor_id, get_labeling_service
from fleet_miner.api.schemas import (
    LabelingConnectionResponse,
    LabelingBatchResponse,
    LabelingProviderConfigureRequest,
    LabelingProviderConfigurationResponse,
    LabelingJobRequest,
    LabelingJobResponse,
    LabelingMappingResponse,
    LabelingPreflightResponse,
    LabelingProjectResponse,
    LabelingProviderResponse,
    LabelingSyncRequest,
    LabelingSyncResponse,
)
from fleet_miner.application.labeling import LabelingError, LabelingService
from fleet_miner.storage.repositories import (
    StorageConflictError,
    StorageLockedError,
    StorageNotFoundError,
    StorageValidationError,
)

router = APIRouter(tags=["labeling"])
IdempotencyKey = Annotated[str, Header(alias="Idempotency-Key", min_length=1)]


def _raise(error: Exception) -> None:
    if isinstance(error, StorageNotFoundError):
        raise HTTPException(status_code=404, detail=str(error)) from error
    if isinstance(error, StorageLockedError):
        raise HTTPException(status_code=423, detail=str(error)) from error
    if isinstance(error, StorageConflictError):
        raise HTTPException(status_code=409, detail=str(error)) from error
    if isinstance(error, StorageValidationError | LabelingError):
        raise HTTPException(status_code=409, detail=str(error)) from error
    raise error


@router.get(
    "/api/labeling/providers", response_model=list[LabelingProviderResponse], operation_id="listLabelingProviders"
)
def list_providers(
    service: Annotated[LabelingService, Depends(get_labeling_service)],
) -> list[LabelingProviderResponse]:
    try:
        return [LabelingProviderResponse.from_snapshot(item) for item in service.providers()]
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.put(
    "/api/labeling/providers/{provider}/configuration",
    response_model=LabelingProviderConfigurationResponse,
    operation_id="configureLabelingProvider",
)
def configure_provider(
    provider: str,
    request: LabelingProviderConfigureRequest,
    service: Annotated[LabelingService, Depends(get_labeling_service)],
) -> LabelingProviderConfigurationResponse:
    try:
        return LabelingProviderConfigurationResponse(**service.configure_provider(
            provider, str(request.base_url), request.api_token, request.verify_tls, request.auth_scheme
        ))
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.get("/api/labeling/batches", response_model=list[LabelingBatchResponse], operation_id="listLabelingBatches")
def list_locked_batches(service: Annotated[LabelingService, Depends(get_labeling_service)]) -> list[LabelingBatchResponse]:
    try:
        return [LabelingBatchResponse.from_snapshot(item) for item in service.locked_batches()]
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.post(
    "/api/labeling/providers/{provider}/connection-test",
    response_model=LabelingConnectionResponse,
    operation_id="testLabelingConnection",
)
def test_connection(
    provider: str, service: Annotated[LabelingService, Depends(get_labeling_service)]
) -> LabelingConnectionResponse:
    try:
        return LabelingConnectionResponse(**service.connection_test(provider.upper()))
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.get(
    "/api/labeling/providers/{provider}/projects",
    response_model=list[LabelingProjectResponse],
    operation_id="listLabelingProjects",
)
def list_projects(
    provider: str, service: Annotated[LabelingService, Depends(get_labeling_service)]
) -> list[LabelingProjectResponse]:
    try:
        return [LabelingProjectResponse(**item) for item in service.list_projects(provider.upper())]
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.post(
    "/api/batches/{batch_id}/labeling-jobs/preflight",
    response_model=LabelingPreflightResponse,
    operation_id="preflightLabelingJob",
)
def preflight_labeling(
    batch_id: str, request: LabelingJobRequest, service: Annotated[LabelingService, Depends(get_labeling_service)]
) -> LabelingPreflightResponse:
    try:
        return LabelingPreflightResponse.from_snapshot(
            service.preflight(batch_id, request.provider, request.external_project_id)
        )
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.post(
    "/api/batches/{batch_id}/labeling-jobs",
    response_model=LabelingJobResponse,
    status_code=201,
    operation_id="createLabelingJob",
)
def create_labeling_job(
    batch_id: str,
    request: LabelingJobRequest,
    idempotency_key: IdempotencyKey,
    actor_id: Annotated[str, Depends(get_actor_id)],
    service: Annotated[LabelingService, Depends(get_labeling_service)],
) -> LabelingJobResponse:
    try:
        return LabelingJobResponse.from_snapshot(
            service.push(batch_id, request.provider, request.external_project_id, actor_id, idempotency_key)
        )
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.get(
    "/api/batches/{batch_id}/labeling-jobs", response_model=list[LabelingJobResponse], operation_id="listLabelingJobs"
)
def list_labeling_jobs(
    batch_id: str, service: Annotated[LabelingService, Depends(get_labeling_service)]
) -> list[LabelingJobResponse]:
    try:
        return [LabelingJobResponse.from_snapshot(item) for item in service.list_jobs(batch_id)]
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.get("/api/labeling-jobs/{job_id}", response_model=LabelingJobResponse, operation_id="getLabelingJob")
def get_labeling_job(
    job_id: str, service: Annotated[LabelingService, Depends(get_labeling_service)]
) -> LabelingJobResponse:
    try:
        return LabelingJobResponse.from_snapshot(service.get_job(job_id))
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.get(
    "/api/labeling-jobs/{job_id}/mappings",
    response_model=list[LabelingMappingResponse],
    operation_id="listLabelingMappings",
)
def list_mappings(
    job_id: str, service: Annotated[LabelingService, Depends(get_labeling_service)]
) -> list[LabelingMappingResponse]:
    try:
        return [LabelingMappingResponse.from_snapshot(item) for item in service.mappings(job_id)]
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.post(
    "/api/labeling-jobs/{job_id}/refresh", response_model=LabelingJobResponse, operation_id="refreshLabelingJob"
)
def refresh_labeling_job(
    job_id: str, service: Annotated[LabelingService, Depends(get_labeling_service)]
) -> LabelingJobResponse:
    try:
        return LabelingJobResponse.from_snapshot(service.refresh(job_id))
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.post("/api/labeling-jobs/{job_id}/sync", response_model=LabelingSyncResponse, operation_id="syncLabelingJob")
def sync_labeling_job(
    job_id: str,
    request: LabelingSyncRequest,
    idempotency_key: IdempotencyKey,
    actor_id: Annotated[str, Depends(get_actor_id)],
    service: Annotated[LabelingService, Depends(get_labeling_service)],
) -> LabelingSyncResponse:
    try:
        return LabelingSyncResponse.from_snapshot(
            service.sync(job_id, actor_id, idempotency_key, failed_only=request.failed_only)
        )
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.get(
    "/api/labeling-jobs/{job_id}/sync-history",
    response_model=list[LabelingSyncResponse],
    operation_id="listLabelingSyncHistory",
)
def sync_history(
    job_id: str, service: Annotated[LabelingService, Depends(get_labeling_service)]
) -> list[LabelingSyncResponse]:
    try:
        return [LabelingSyncResponse.from_snapshot(item) for item in service.sync_history(job_id)]
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")
