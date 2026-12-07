"""Batch summary, lock, and approved-only export transport."""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Response

from fleet_miner.api.dependencies import get_actor_id, get_actor_role, get_batch_service, get_export_service, require_actor_role
from fleet_miner.api.schemas import (
    BatchSummaryResponse,
    ExportDeleteResponse,
    ExportPreviewRequest,
    LocalImageExportRequest,
    LocalImageExportResponse,
    LocalImageExportJobResponse,
    ExportPreviewResponse,
    ExportResponse,
    LockBatchRequestV1,
)
from fleet_miner.application.batch import BatchNotLockableError, BatchService
from fleet_miner.application.batch_export import BatchExportService
from fleet_miner.storage.repositories import (
    StorageConflictError,
    StorageLockedError,
    StorageNotFoundError,
    StorageValidationError,
)

router = APIRouter(tags=["batches", "exports"])
IdempotencyKey = Annotated[str, Header(alias="Idempotency-Key", min_length=1)]


def _raise(error: Exception) -> None:
    if isinstance(error, StorageNotFoundError):
        raise HTTPException(status_code=404, detail=str(error)) from error
    if isinstance(error, StorageLockedError):
        raise HTTPException(status_code=423, detail=str(error)) from error
    if isinstance(error, StorageConflictError):
        raise HTTPException(status_code=409, detail=str(error)) from error
    if isinstance(error, StorageValidationError | BatchNotLockableError):
        raise HTTPException(status_code=409, detail=str(error)) from error
    raise error


@router.post("/api/runs/{run_id}/batch", response_model=BatchSummaryResponse, operation_id="ensureRunBatch")
def ensure_run_batch(run_id: str, _: Annotated[str, Depends(get_actor_id)], service: Annotated[BatchService, Depends(get_batch_service)]) -> BatchSummaryResponse:
    try:
        return BatchSummaryResponse.from_snapshot(service.ensure_batch(run_id))
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.get("/api/batches/{batch_id}/summary", response_model=BatchSummaryResponse, operation_id="getBatchSummary")
def get_batch_summary(batch_id: str, _: Annotated[str, Depends(get_actor_id)], service: Annotated[BatchService, Depends(get_batch_service)]) -> BatchSummaryResponse:
    try:
        return BatchSummaryResponse.from_snapshot(service.get_summary(batch_id))
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.post("/api/batches/{batch_id}/lock", response_model=BatchSummaryResponse, operation_id="lockBatch")
def lock_batch(batch_id: str, request: LockBatchRequestV1, idempotency_key: IdempotencyKey, actor_id: Annotated[str, Depends(get_actor_id)], actor_role: Annotated[str, Depends(get_actor_role)], service: Annotated[BatchService, Depends(get_batch_service)]) -> BatchSummaryResponse:
    require_actor_role(actor_role, "LABELING_MANAGER")
    try:
        return BatchSummaryResponse.from_snapshot(service.lock_batch(batch_id=batch_id, actor_id=actor_id, expected_revision=request.expected_revision, idempotency_key=idempotency_key))
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.get("/api/batches/{batch_id}/exports", response_model=list[ExportResponse], operation_id="listBatchExports")
def list_batch_exports(batch_id: str, _: Annotated[str, Depends(get_actor_id)], service: Annotated[BatchExportService, Depends(get_export_service)]) -> list[ExportResponse]:
    try:
        return [ExportResponse.from_snapshot(item) for item in service.list_exports(batch_id)]
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.post("/api/batches/{batch_id}/exports/preview", response_model=ExportPreviewResponse, operation_id="previewBatchExport")
def preview_batch_export(batch_id: str, request: ExportPreviewRequest, _: Annotated[str, Depends(get_actor_id)], service: Annotated[BatchExportService, Depends(get_export_service)]) -> ExportPreviewResponse:
    try:
        return ExportPreviewResponse.from_snapshot(service.preview(batch_id, request.format))
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.post("/api/batches/{batch_id}/exports", response_model=ExportResponse, status_code=201, operation_id="exportBatch")
def create_batch_export(batch_id: str, request: ExportPreviewRequest, idempotency_key: IdempotencyKey, actor_id: Annotated[str, Depends(get_actor_id)], actor_role: Annotated[str, Depends(get_actor_role)], service: Annotated[BatchExportService, Depends(get_export_service)]) -> ExportResponse:
    require_actor_role(actor_role, "LABELING_MANAGER")
    try:
        return ExportResponse.from_snapshot(service.create(batch_id=batch_id, actor_id=actor_id, idempotency_key=idempotency_key, format=request.format))
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.post("/api/batches/{batch_id}/exports/images/local", response_model=LocalImageExportResponse, operation_id="exportBatchImagesLocal")
def export_batch_images_local(batch_id: str, request: LocalImageExportRequest, actor_role: Annotated[str, Depends(get_actor_role)], service: Annotated[BatchExportService, Depends(get_export_service)]) -> LocalImageExportResponse:
    require_actor_role(actor_role, "LABELING_MANAGER")
    try:
        result = service.export_images_local(batch_id=batch_id, destination_root=request.destination_root, folder_name=request.folder_name)
        return LocalImageExportResponse(batch_id=result.batch_id, run_id=result.run_id, status=result.status, exported_count=result.exported_count, destination=result.destination)
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.post("/api/batches/{batch_id}/exports/images/local/jobs", response_model=LocalImageExportJobResponse, status_code=202, operation_id="startBatchImagesLocalExportJob")
def start_batch_images_local_export_job(batch_id: str, request: LocalImageExportRequest, background_tasks: BackgroundTasks, actor_role: Annotated[str, Depends(get_actor_role)], service: Annotated[BatchExportService, Depends(get_export_service)]) -> LocalImageExportJobResponse:
    require_actor_role(actor_role, "LABELING_MANAGER")
    try:
        job = service.start_image_export_job(batch_id=batch_id, destination_root=request.destination_root, folder_name=request.folder_name)
        if job.state == "PENDING":
            background_tasks.add_task(service.run_image_export_job, job_id=job.job_id)
        return LocalImageExportJobResponse.from_snapshot(job)
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.get("/api/batches/{batch_id}/exports/images/local/jobs/{job_id}", response_model=LocalImageExportJobResponse, operation_id="getBatchImagesLocalExportJob")
def get_batch_images_local_export_job(batch_id: str, job_id: str, actor_role: Annotated[str, Depends(get_actor_role)], service: Annotated[BatchExportService, Depends(get_export_service)]) -> LocalImageExportJobResponse:
    require_actor_role(actor_role, "LABELING_MANAGER")
    try:
        return LocalImageExportJobResponse.from_snapshot(service.get_image_export_job(batch_id=batch_id, job_id=job_id))
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.delete("/api/batches/{batch_id}/exports/{export_id}", response_model=ExportDeleteResponse, operation_id="deleteBatchExport")
def delete_batch_export(batch_id: str, export_id: str, _: Annotated[str, Depends(get_actor_id)], actor_role: Annotated[str, Depends(get_actor_role)], service: Annotated[BatchExportService, Depends(get_export_service)]) -> ExportDeleteResponse:
    require_actor_role(actor_role, "LABELING_MANAGER")
    try:
        service.delete(batch_id=batch_id, export_id=export_id)
        return ExportDeleteResponse(batch_id=batch_id, export_id=export_id, deleted=True)
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.get("/api/batches/{batch_id}/exports/{export_id}", response_model=ExportResponse, operation_id="getBatchExport")
def get_batch_export(batch_id: str, export_id: str, _: Annotated[str, Depends(get_actor_id)], service: Annotated[BatchExportService, Depends(get_export_service)]) -> ExportResponse:
    try:
        return ExportResponse.from_snapshot(service.get_export(batch_id, export_id))
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")


@router.get("/api/batches/{batch_id}/exports/{export_id}/download", operation_id="downloadBatchExport")
def download_batch_export(batch_id: str, export_id: str, _: Annotated[str, Depends(get_actor_id)], service: Annotated[BatchExportService, Depends(get_export_service)]) -> Response:
    try:
        content, media_type, filename = service.download(batch_id, export_id)
        return Response(content=content, media_type=media_type, headers={"Content-Disposition": f'attachment; filename="{filename}"'})
    except Exception as error:
        _raise(error)
        raise AssertionError("unreachable")
