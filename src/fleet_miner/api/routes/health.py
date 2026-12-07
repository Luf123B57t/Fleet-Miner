from fastapi import APIRouter
from pydantic import BaseModel

from fleet_miner import __version__

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        service="fleet-miner",
        version=__version__,
    )
