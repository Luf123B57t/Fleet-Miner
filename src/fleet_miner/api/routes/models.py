"""Read-only product model catalog transport."""

from typing import Annotated

from fastapi import APIRouter, Depends

from fleet_miner.api.dependencies import get_model_verification_service
from fleet_miner.api.schemas import (
    ModelCatalogResponse,
    ModelTaskCatalogResponse,
    VerifyModelRequest,
    VerifyModelResponse,
)
from fleet_miner.application.model_verification import ModelVerificationService
from fleet_miner.application.production_profiles import list_model_catalog

router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("/catalog", response_model=ModelCatalogResponse)
def list_model_catalog_route() -> ModelCatalogResponse:
    return ModelCatalogResponse(tasks=[ModelTaskCatalogResponse.from_catalog(task) for task in list_model_catalog()])


@router.post("/verify", response_model=VerifyModelResponse, operation_id="verifyModel")
def verify_model_route(
    request: VerifyModelRequest,
    service: Annotated[ModelVerificationService, Depends(get_model_verification_service)],
) -> VerifyModelResponse:
    return VerifyModelResponse.from_result(service.verify(request.to_command()))
