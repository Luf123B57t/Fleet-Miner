from typing import Annotated, Protocol

from fastapi import Depends, Header, HTTPException, Request

from fleet_miner.application.batch import BatchService
from fleet_miner.application.batch_export import BatchExportService
from fleet_miner.application.labeling import LabelingService
from fleet_miner.application.dataset_management import DatasetManagementService
from fleet_miner.application.ports import CreateRunCommand, DatasetIngestionPort, ReviewContractPort, RunWorkflowPort
from fleet_miner.application.preflight import RunPreflightReadiness
from fleet_miner.application.model_verification import ModelVerificationService
from fleet_miner.application.shell import ShellReadService
from fleet_miner.application.selection_comparison import SelectionComparisonService
from fleet_miner.config import Settings, get_settings


def get_app_settings() -> Settings:
    return get_settings()


class ApplicationServices(Protocol):
    run_service: RunWorkflowPort
    ingestion_service: DatasetIngestionPort
    preflight_service: "RunPreflightPort"
    model_verification_service: ModelVerificationService
    review_service: ReviewContractPort
    selection_comparison_service: SelectionComparisonService
    batch_service: BatchService
    export_service: BatchExportService
    labeling_service: LabelingService
    shell_service: ShellReadService
    known_reference_service: object
    dataset_management_service: DatasetManagementService


class RunPreflightPort(Protocol):
    def preflight(self, command: CreateRunCommand) -> RunPreflightReadiness: ...


def get_application_services(request: Request) -> ApplicationServices:
    return request.app.state.application_services


def get_run_service(
    services: Annotated[ApplicationServices, Depends(get_application_services)],
) -> RunWorkflowPort:
    return services.run_service


def get_preflight_service(
    services: Annotated[ApplicationServices, Depends(get_application_services)],
) -> RunPreflightPort:
    return services.preflight_service


def get_model_verification_service(
    services: Annotated[ApplicationServices, Depends(get_application_services)],
) -> ModelVerificationService:
    return services.model_verification_service


def get_ingestion_service(
    services: Annotated[ApplicationServices, Depends(get_application_services)],
) -> DatasetIngestionPort:
    return services.ingestion_service


def get_review_service(
    services: Annotated[ApplicationServices, Depends(get_application_services)],
) -> ReviewContractPort:
    return services.review_service


def get_selection_comparison_service(
    services: Annotated[ApplicationServices, Depends(get_application_services)],
) -> SelectionComparisonService:
    return services.selection_comparison_service


def get_batch_service(
    services: Annotated[ApplicationServices, Depends(get_application_services)],
) -> BatchService:
    return services.batch_service


def get_export_service(
    services: Annotated[ApplicationServices, Depends(get_application_services)],
) -> BatchExportService:
    return services.export_service


def get_labeling_service(
    services: Annotated[ApplicationServices, Depends(get_application_services)],
) -> LabelingService:
    return services.labeling_service


def get_actor_id(actor_id: Annotated[str | None, Header(alias="X-Actor-Id")] = None) -> str:
    return actor_id or "api-user"


ActorRole = str


def get_actor_role(actor_role: Annotated[str | None, Header(alias="X-Actor-Role")] = None) -> ActorRole:
    """Normalize the lightweight MVP role header used by the React demo."""
    normalized = (actor_role or "PERCEPTION_ENGINEER").strip().upper()
    aliases = {"ENGINEER": "PERCEPTION_ENGINEER", "REVIEWER": "LABELING_MANAGER"}
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"PERCEPTION_ENGINEER", "LABELING_MANAGER"}:
        raise HTTPException(status_code=403, detail="Vai trò không được phép thực hiện thao tác này.")
    return normalized


def require_actor_role(actor_role: ActorRole, *allowed: ActorRole) -> None:
    if actor_role not in allowed:
        raise HTTPException(status_code=403, detail="Vai trò hiện tại không được phép thực hiện thao tác này.")


def get_shell_service(
    services: Annotated[ApplicationServices, Depends(get_application_services)],
) -> ShellReadService:
    return services.shell_service


def get_known_reference_service(services: Annotated[ApplicationServices, Depends(get_application_services)]):
    return services.known_reference_service


def get_dataset_management_service(
    services: Annotated[ApplicationServices, Depends(get_application_services)],
) -> DatasetManagementService:
    return services.dataset_management_service
