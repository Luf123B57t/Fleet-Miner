"""Run-workflow HTTP transport with no storage or algorithm implementation."""

from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query

from fleet_miner.api.dependencies import (
    RunPreflightPort,
    get_actor_id,
    get_actor_role,
    get_preflight_service,
    get_run_service,
    get_shell_service,
    require_actor_role,
)
from fleet_miner.api.schemas import (
    CreateRunRequest,
    JobReceiptResponse,
    RetryRunRequest,
    RunHistoryResponse,
    RunPreflightRequest,
    RunPreflightResponse,
    RunResponse,
    RunStatusResponse,
)
from fleet_miner.application.ports import RunWorkflowPort
from fleet_miner.application.preflight import ProductionRunPreflightError
from fleet_miner.application.run_service import RunDispatchError
from fleet_miner.application.shell import ShellReadService
from fleet_miner.domain.enums import PerceptionTask, RunStatus

router = APIRouter(prefix="/api/runs", tags=["runs"])

IdempotencyKey = Annotated[str, Header(alias="Idempotency-Key", min_length=1)]


@router.get("", response_model=RunHistoryResponse, operation_id="listRuns")
def list_runs(
    service: Annotated[ShellReadService, Depends(get_shell_service)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
    status: Annotated[RunStatus | None, Query()] = None,
    dataset_id: Annotated[str | None, Query(min_length=1)] = None,
    task: Annotated[PerceptionTask | None, Query()] = None,
) -> RunHistoryResponse:
    return RunHistoryResponse.from_page(
        service.list_runs(offset=offset, limit=limit, status=status, dataset_id=dataset_id, task=task)
    )


@router.post("/preflight", response_model=RunPreflightResponse, operation_id="preflightRun")
def preflight_run(
    request: RunPreflightRequest,
    service: Annotated[RunPreflightPort, Depends(get_preflight_service)],
) -> RunPreflightResponse:
    return RunPreflightResponse.from_readiness(service.preflight(request.to_command()))


@router.post("", response_model=RunResponse)
def create_run(
    request: CreateRunRequest,
    service: Annotated[RunWorkflowPort, Depends(get_run_service)],
    actor_id: Annotated[str, Depends(get_actor_id)],
    actor_role: Annotated[str, Depends(get_actor_role)],
    idempotency_key: IdempotencyKey,
) -> RunResponse:
    require_actor_role(actor_role, "PERCEPTION_ENGINEER")
    try:
        created = service.create_run(
            request.to_command(), actor_id, idempotency_key=idempotency_key
        )
    except ProductionRunPreflightError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return RunResponse.from_run(created, request.to_command())


@router.post("/{run_id}/start", response_model=JobReceiptResponse)
def start_run(
    run_id: str,
    service: Annotated[RunWorkflowPort, Depends(get_run_service)],
    actor_id: Annotated[str, Depends(get_actor_id)],
    actor_role: Annotated[str, Depends(get_actor_role)],
    idempotency_key: IdempotencyKey,
) -> JobReceiptResponse:
    require_actor_role(actor_role, "PERCEPTION_ENGINEER")
    try:
        receipt = service.start_run(run_id, actor_id, idempotency_key)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RunDispatchError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return JobReceiptResponse.model_validate(asdict(receipt))


@router.get("/{run_id}", response_model=RunResponse)
def get_run(
    run_id: str,
    service: Annotated[RunWorkflowPort, Depends(get_run_service)],
    actor_id: Annotated[str, Depends(get_actor_id)],
) -> RunResponse:
    try:
        return RunResponse.from_run(
            service.get_run(run_id, actor_id),
            service.get_run_command(run_id, actor_id),
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.get("/{run_id}/status", response_model=RunStatusResponse)
def get_run_status(
    run_id: str,
    service: Annotated[RunWorkflowPort, Depends(get_run_service)],
    actor_id: Annotated[str, Depends(get_actor_id)],
) -> RunStatusResponse:
    try:
        return RunStatusResponse.from_snapshot(service.get_run_status(run_id, actor_id))
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


@router.post("/{run_id}/retry", response_model=JobReceiptResponse)
def retry_run(
    run_id: str,
    request: RetryRunRequest,
    service: Annotated[RunWorkflowPort, Depends(get_run_service)],
    actor_id: Annotated[str, Depends(get_actor_id)],
    actor_role: Annotated[str, Depends(get_actor_role)],
    idempotency_key: IdempotencyKey,
) -> JobReceiptResponse:
    require_actor_role(actor_role, "PERCEPTION_ENGINEER")
    try:
        receipt = service.retry_run(
            run_id,
            actor_id,
            idempotency_key,
            from_stage=request.from_stage,
            invalidate_stale_cache=request.invalidate_stale_cache,
        )
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RunDispatchError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        if (
            "Retry requires downstream stage invalidation" in str(error)
            or "not a durable processing stage" in str(error)
        ):
            raise HTTPException(status_code=422, detail=str(error)) from error
        raise HTTPException(status_code=409, detail=str(error)) from error
    return JobReceiptResponse.model_validate(asdict(receipt))
