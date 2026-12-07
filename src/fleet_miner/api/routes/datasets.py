"""Dataset indexing HTTP transport; all ingestion stays behind its port."""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request, status

from fleet_miner.api.dependencies import get_actor_id, get_actor_role, get_dataset_management_service, get_ingestion_service, get_known_reference_service, get_shell_service, require_actor_role
from fleet_miner.api.schemas import (
    AnnotationSourceRequest,
    AnnotationValidationResponse,
    CalibrationBuildRequest,
    CalibrationBuildResponse,
    CalibrationSplitRequest,
    CalibrationSplitResponse,
    DatasetIndexRequest,
    DatasetIndexResponse,
    DatasetPageResponse,
    DatasetPartitionResponse,
    DatasetRecordResponse,
    DatasetDeleteResponse,
    DatasetReuseConfigResponse,
    PrepareDatasetPartitionRequest,
    KnownReferenceRequest,
    KnownReferenceResponse,
    KnownReferenceBuildResponse,
)
from fleet_miner.application.ports import DatasetIngestionPort
from fleet_miner.application.shell import ShellReadService
from fleet_miner.data.errors import DatasetError
from fleet_miner.application.known_reference import KnownReferenceBuildNotFoundError, KnownReferenceError
from fleet_miner.storage.repositories import StorageConflictError, StorageNotFoundError, StorageValidationError

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


def _bootstrap_service(request):
    service = getattr(request.app.state.application_services, "annotation_bootstrap_service", None)
    if service is None:
        raise HTTPException(status_code=501, detail="Annotation calibration bootstrap is unavailable")
    return service


def _calibration_build_service(request):
    service = getattr(request.app.state.application_services, "calibration_build_service", None)
    if service is None:
        raise HTTPException(status_code=501, detail="LIUS calibration build is unavailable")
    return service


@router.get("", response_model=DatasetPageResponse, operation_id="listDatasets")
def list_datasets(
    service: Annotated[ShellReadService, Depends(get_shell_service)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> DatasetPageResponse:
    return DatasetPageResponse.from_page(service.list_datasets(offset=offset, limit=limit))


@router.get("/{dataset_id}", response_model=DatasetRecordResponse, operation_id="getDataset")
def get_dataset(
    dataset_id: str,
    service: Annotated[ShellReadService, Depends(get_shell_service)],
) -> DatasetRecordResponse:
    try:
        return DatasetRecordResponse.from_snapshot(service.get_dataset(dataset_id))
    except StorageNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/index", response_model=DatasetIndexResponse)
def index_dataset(
    request: DatasetIndexRequest,
    service: Annotated[DatasetIngestionPort, Depends(get_ingestion_service)],
    actor_id: Annotated[str, Depends(get_actor_id)],
) -> DatasetIndexResponse:
    try:
        result = service.index_dataset(request.to_command(), actor_id)
    except (DatasetError, ValueError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except StorageConflictError as error:
        raise HTTPException(
            status_code=409,
            detail="Dataset có FrameRecord đã tồn tại nhưng nội dung canonical không còn khớp với lần index mới. Nếu đây là dataset đã lưu, hãy dùng cơ chế reuse thay vì index lại.",
        ) from error
    except StorageValidationError as error:
        raise HTTPException(
            status_code=409,
            detail="Dataset ID đã tồn tại nhưng trỏ tới nguồn dữ liệu hoặc cấu hình khác. Hãy dùng dataset đã lưu hoặc đổi tên dataset.",
        ) from error
    return DatasetIndexResponse.from_result(result)


@router.post("/{dataset_id}/annotation-source/validate", response_model=AnnotationValidationResponse)
def validate_annotation_source(dataset_id: str, payload: AnnotationSourceRequest, request: Request):
    service = _bootstrap_service(request)
    try:
        result = service.validate(dataset_id, status=payload.annotation_status,
                                  annotation_format=payload.annotation_format, annotation_uri=payload.annotation_uri)
        return AnnotationValidationResponse.from_value(result, supported_formats=service.supported_formats())
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.put("/{dataset_id}/annotation-source", response_model=AnnotationValidationResponse)
def save_annotation_source(dataset_id: str, payload: AnnotationSourceRequest, request: Request):
    service = _bootstrap_service(request)
    try:
        result = service.persist(dataset_id, status=payload.annotation_status, annotation_format=payload.annotation_format,
                                 annotation_uri=payload.annotation_uri, use_for_calibration=payload.use_for_calibration,
                                 simulation_mode=payload.simulation_mode)
        return AnnotationValidationResponse.from_value(result, supported_formats=service.supported_formats())
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/{dataset_id}/partitions", response_model=DatasetPartitionResponse)
def prepare_dataset_partition(dataset_id: str, payload: PrepareDatasetPartitionRequest, request: Request):
    try:
        partition = _bootstrap_service(request).prepare_partition(payload.to_command(dataset_id))
        return DatasetPartitionResponse.from_partition(partition)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/{reference_dataset_id}/known-reference", response_model=KnownReferenceResponse)
def materialize_known_reference(reference_dataset_id: str, payload: KnownReferenceRequest, service=Depends(get_known_reference_service)):
    try:
        return KnownReferenceResponse.from_snapshot(service.materialize(reference_dataset_id, payload.current_dataset_id))
    except StorageNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except KnownReferenceError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/{reference_dataset_id}/known-reference/builds", response_model=KnownReferenceBuildResponse, status_code=status.HTTP_202_ACCEPTED)
def start_known_reference_build(reference_dataset_id: str, payload: KnownReferenceRequest, background_tasks: BackgroundTasks, service=Depends(get_known_reference_service)) -> KnownReferenceBuildResponse:
    try:
        build = service.create_build(reference_dataset_id, payload.current_dataset_id)
    except StorageNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except KnownReferenceError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    background_tasks.add_task(service.run_build, build.build_id)
    return KnownReferenceBuildResponse.from_snapshot(build)


@router.get("/{reference_dataset_id}/known-reference/builds/{build_id}", response_model=KnownReferenceBuildResponse)
def get_known_reference_build(reference_dataset_id: str, build_id: str, service=Depends(get_known_reference_service)) -> KnownReferenceBuildResponse:
    try:
        return KnownReferenceBuildResponse.from_snapshot(service.get_build(reference_dataset_id, build_id))
    except KnownReferenceBuildNotFoundError as error:
        raise HTTPException(status_code=404, detail="Known Reference build was not found") from error


@router.get("/{dataset_id}/reuse-config", response_model=DatasetReuseConfigResponse, operation_id="getDatasetReuseConfig")
def get_dataset_reuse_config(dataset_id: str, service=Depends(get_dataset_management_service)) -> DatasetReuseConfigResponse:
    try:
        return DatasetReuseConfigResponse(**service.reuse_config(dataset_id))
    except StorageNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.delete("/{dataset_id}", response_model=DatasetDeleteResponse)
def delete_dataset(dataset_id: str, actor_role: Annotated[str, Depends(get_actor_role)], service=Depends(get_dataset_management_service)) -> DatasetDeleteResponse:
    require_actor_role(actor_role, "PERCEPTION_ENGINEER")
    if False:  # service is injected from the application composition root
        raise HTTPException(status_code=501, detail="Xóa dataset chưa khả dụng.")
    try:
        service.delete_dataset(dataset_id)
    except StorageNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except StorageConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return DatasetDeleteResponse(dataset_id=dataset_id, deleted=True)


@router.post("/{dataset_id}/calibration-splits/plan", response_model=CalibrationSplitResponse)
def plan_calibration_split(dataset_id: str, payload: CalibrationSplitRequest, request: Request):
    try:
        return CalibrationSplitResponse(**_bootstrap_service(request).plan_split(dataset_id, seed=payload.seed, top_k=payload.top_k).payload())
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post("/{dataset_id}/calibration-builds", response_model=CalibrationBuildResponse)
def build_calibration(dataset_id: str, payload: CalibrationBuildRequest, request: Request):
    try:
        return CalibrationBuildResponse(**_calibration_build_service(request).build(
            dataset_id=dataset_id, split_id=payload.split_id, model=payload.model.to_command(),
        ))
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
