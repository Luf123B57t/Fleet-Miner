"""Focused FastAPI transport tests using only application-boundary fakes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fleet_miner.api.main import create_app
from fleet_miner.application.batch_export import LocalImageExportJobSnapshot
from fleet_miner.application.bootstrap import _database_path
from fleet_miner.application.known_reference import (
    KnownReferenceBuildNotFoundError,
    KnownReferenceBuildSnapshot,
    KnownReferenceSnapshot,
)
from fleet_miner.application.model_verification import ModelVerificationResult
from fleet_miner.application.ports import (
    CreateRunCommand,
    DatasetIndexResult,
    DatasetManifestSnapshot,
    JobReceipt,
    LocalImageExportSnapshot,
    RunProgressSnapshot,
    RunStageSnapshot,
    RunStatusSnapshot,
    ValidationIssueSnapshot,
)
from fleet_miner.application.preflight import ReadinessCheck, RunPreflightReadiness
from fleet_miner.config import Settings
from fleet_miner.domain.enums import RunStatus, SelectionStrategy
from fleet_miner.domain.errors import ConfigurationError
from fleet_miner.domain.models import SelectionRun


@dataclass
class FakeRunService:
    created_command: object | None = None
    created_idempotency_key: str | None = None
    started: tuple[str, str, str] | None = None
    retried: tuple[str, str, str, str | None] | None = None

    def create_run(self, command: object, actor_id: str, *, idempotency_key: str | None = None) -> SelectionRun:
        self.created_command = command
        self.created_idempotency_key = idempotency_key
        return self.get_run("run-api", actor_id)

    def start_run(self, run_id: str, actor_id: str, idempotency_key: str) -> JobReceipt:
        self.started = (run_id, actor_id, idempotency_key)
        return self._receipt(run_id, idempotency_key)

    def retry_run(
        self,
        run_id: str,
        actor_id: str,
        idempotency_key: str,
        *,
        from_stage: str | None = None,
        invalidate_stale_cache: bool = True,
    ) -> JobReceipt:
        assert invalidate_stale_cache
        self.retried = (run_id, actor_id, idempotency_key, from_stage)
        return self._receipt(run_id, idempotency_key)

    @staticmethod
    def _receipt(run_id: str, key: str) -> JobReceipt:
        return JobReceipt(
            job_id="job-api",
            run_id=run_id,
            state="PENDING",
            stage="INGESTION",
            created_at=datetime.now(UTC),
            idempotency_key=key,
        )

    @staticmethod
    def get_run(run_id: str, _: str) -> SelectionRun:
        return SelectionRun(
            run_id=run_id,
            strategy=SelectionStrategy.HYBRID,
            status=RunStatus.QUEUED,
            seed=7,
            created_at=datetime.now(UTC),
        )

    @staticmethod
    def get_run_command(_: str, __: str) -> CreateRunCommand:
        from fleet_miner.api.schemas import CreateRunRequest

        return CreateRunRequest.model_validate(_create_request()).to_command()

    @staticmethod
    def get_run_status(run_id: str, _: str) -> RunStatusSnapshot:
        return RunStatusSnapshot(
            run_id=run_id,
            state=RunStatus.FAILED,
            progress=RunProgressSnapshot(
                stage="SCORING",
                processed_frames=4,
                total_frames=10,
                failed_frames=1,
                percent=40.0,
            ),
            revision=3,
            updated_at=datetime.now(UTC),
            last_error="configured scorer failed",
            failed_stage="SCORING",
            retryable=True,
            completed_stages=("INGESTION", "QUALITY", "PERCEPTION", "EMBEDDING"),
            stages=(
                RunStageSnapshot("INGESTION", "completed"),
                RunStageSnapshot("QUALITY", "completed"),
                RunStageSnapshot("PERCEPTION", "completed"),
                RunStageSnapshot("EMBEDDING", "completed"),
                RunStageSnapshot("SCORING", "failed"),
                RunStageSnapshot("SELECTION", "waiting"),
                RunStageSnapshot("PERSISTENCE", "waiting"),
            ),
        )


class FakeIngestionService:
    def __init__(self) -> None:
        self.command: object | None = None

    def index_dataset(self, command: object, _: str) -> DatasetIndexResult:
        self.command = command
        return DatasetIndexResult(
            dataset=DatasetManifestSnapshot(
                dataset_id="dataset-api",
                root_uri=command.root_uri,
                source_type=command.source_type,
                camera=command.camera,
                schema_version=command.schema_version,
            ),
            total_items=5,
            valid_items=4,
            invalid_items=1,
            duplicate_ids=0,
            issues=(ValidationIssueSnapshot(field="timestamp", message="invalid timestamp"),),
            compatibility="CORE",
            compatibility_limitations=("temporal filtering is limited",),
            field_availability={
                "image_uri": 4,
                "frame_id": 4,
                "scene": 2,
                "timestamp": 0,
                "camera_channel": 4,
            },
        )


class FakePreflightService:
    def __init__(self) -> None:
        self.command = None

    def preflight(self, command):
        self.command = command
        return RunPreflightReadiness(
            ready=False,
            checks=(ReadinessCheck("UNSUPPORTED_MODEL_VERSION", "blocked", True, "unsupported"),),
            blocking_reasons=("UNSUPPORTED_MODEL_VERSION",),
            requested_weights=command.selection.weights,
            effective_weights=command.selection.weights,
            novelty_status="unavailable",
            novelty_reason="UNSUPPORTED_MODEL_VERSION",
            model_profile=None,
            canonical_command=command,
            dataset_frame_count=None,
        )


class FakeModelVerificationService:
    def verify(self, command):
        return ModelVerificationResult(
            verified=False,
            model_id=command.model_id,
            task=None,
            architecture=None,
            variant=None,
            checkpoint_status="blocked",
            checkpoint_kind=None,
            checkpoint_layout=None,
            requested_device=command.device,
            resolved_device=None,
            declared_capabilities={},
            verified_capabilities=None,
            uncertainty_method=None,
            calibration_required=None,
            verification_version="model-verify/1",
            verification_fingerprint=None,
            blocker_code="UNSUPPORTED_MODEL_ID",
            blocker_reason="unsupported production model_id",
        )


class FakeKnownReferenceService:
    def __init__(self) -> None:
        self.build_id = "known-ref-build-api"
        self.ran = False

    def create_build(self, reference_dataset_id: str, current_dataset_id: str) -> KnownReferenceBuildSnapshot:
        assert (reference_dataset_id, current_dataset_id) == ("reference", "current")
        return self._snapshot("PENDING")

    def run_build(self, build_id: str) -> None:
        assert build_id == self.build_id
        self.ran = True

    def get_build(self, reference_dataset_id: str, build_id: str) -> KnownReferenceBuildSnapshot:
        if reference_dataset_id != "reference" or build_id != self.build_id:
            raise KnownReferenceBuildNotFoundError()
        return self._snapshot("COMPLETED")

    def _snapshot(self, state: str) -> KnownReferenceBuildSnapshot:
        completed = state == "COMPLETED"
        return KnownReferenceBuildSnapshot(
            build_id=self.build_id, reference_dataset_id="reference", current_dataset_id="current", state=state,
            processed_frames=2 if completed else 0, total_frames=2, current_frame_id="frame-2" if completed else None,
            result=KnownReferenceSnapshot("reference", "known-api", "artifact.json", "hash", 2, "fake", "v1") if completed else None,
            error=None,
        )


class FakeLocalImageExportService:
    def __init__(self) -> None:
        self.job = LocalImageExportJobSnapshot("image-export-api", "batch-api", "run-api", "PENDING", 0, 1, None, None, None)

    def export_images_local(self, *, batch_id: str, destination_root: str, folder_name: str) -> LocalImageExportSnapshot:
        if batch_id == "missing":
            from fleet_miner.storage.repositories import StorageNotFoundError
            raise StorageNotFoundError("batches.batch_id 'missing' does not exist")
        assert (destination_root, folder_name) == ("C:/exports", "approved")
        return LocalImageExportSnapshot(batch_id=batch_id, run_id="run-api", status="COMPLETED", exported_count=1, destination="C:/exports/approved")

    def start_image_export_job(self, *, batch_id: str, destination_root: str, folder_name: str) -> LocalImageExportJobSnapshot:
        assert (batch_id, destination_root, folder_name) == ("batch-api", "C:/exports", "approved")
        return self.job

    def run_image_export_job(self, *, job_id: str) -> None:
        assert job_id == self.job.job_id
        self.job = LocalImageExportJobSnapshot(job_id, "batch-api", "run-api", "COMPLETED", 1, 1, "frame-api", "C:/exports/approved", None)

    def get_image_export_job(self, *, batch_id: str, job_id: str) -> LocalImageExportJobSnapshot:
        if batch_id != "batch-api" or job_id != self.job.job_id:
            from fleet_miner.storage.repositories import StorageNotFoundError
            raise StorageNotFoundError("image export job does not exist")
        return self.job


def _client() -> tuple[TestClient, FakeRunService, FakeIngestionService, FakePreflightService]:
    runs = FakeRunService()
    ingestion = FakeIngestionService()
    preflight = FakePreflightService()
    app = create_app(application_services=SimpleNamespace(
        run_service=runs,
        ingestion_service=ingestion,
        preflight_service=preflight,
        model_verification_service=FakeModelVerificationService(),
    ))
    return TestClient(app), runs, ingestion, preflight


def _create_request() -> dict[str, object]:
    return {
        "name": "api-demo",
        "dataset_id": "dataset-api",
        "model": {
            "model_version": "v1",
            "perception_task": "detection",
            "model_id": "configured-model",
            "model_family": "configured",
        },
        "encoder": {"encoder_name": "encoder", "encoder_version": "v1", "dimension": 512, "normalized": True},
        "privacy": {"mode": "PUBLIC_DATA", "fail_closed": True},
        "selection": {
            "strategy": "hybrid",
            "top_k": 10,
            "seed": 7,
            "config_version": "selection-v1",
            "weights": {"uncertainty": 0.5, "novelty": 0.3, "rarity": 0.2, "quality": 0.0},
            "constraints": {},
        },
    }


def test_local_image_export_route_is_registered_and_distinguishes_resource_404() -> None:
    app = create_app(application_services=SimpleNamespace(export_service=FakeLocalImageExportService()))
    headers = {"X-Actor-Role": "LABELING_MANAGER"}
    with TestClient(app) as client:
        exported = client.post("/api/batches/batch-api/exports/images/local", json={"destination_root": "C:/exports", "folder_name": "approved"}, headers=headers)
        missing = client.post("/api/batches/missing/exports/images/local", json={"destination_root": "C:/exports", "folder_name": "approved"}, headers=headers)

    assert exported.status_code == 200
    assert exported.json() == {"batch_id": "batch-api", "run_id": "run-api", "status": "COMPLETED", "exported_count": 1, "destination": "C:/exports/approved"}
    assert missing.status_code == 404
    assert missing.json()["detail"] == "batches.batch_id 'missing' does not exist"


def test_local_image_export_job_transport_returns_202_then_status() -> None:
    app = create_app(application_services=SimpleNamespace(export_service=FakeLocalImageExportService()))
    headers = {"X-Actor-Role": "LABELING_MANAGER"}
    with TestClient(app) as client:
        started = client.post("/api/batches/batch-api/exports/images/local/jobs", json={"destination_root": "C:/exports", "folder_name": "approved"}, headers=headers)
        completed = client.get("/api/batches/batch-api/exports/images/local/jobs/image-export-api", headers=headers)
        missing = client.get("/api/batches/batch-api/exports/images/local/jobs/missing", headers=headers)

    assert started.status_code == 202
    assert started.json()["total_count"] == 1
    assert completed.json()["state"] == "COMPLETED"
    assert missing.status_code == 404


def test_health_and_dataset_index_translate_to_ingestion_boundary() -> None:
    client, _, ingestion, _ = _client()
    with client:
        health = client.get("/api/health")
        response = client.post(
            "/api/datasets/index",
            json={"name": "dataset", "root_uri": "/tmp/data", "source_type": "FOLDER"},
        )

    assert health.status_code == 200
    assert response.status_code == 200
    body = response.json()
    assert body["compatibility"] == "CORE"
    assert body["core_compatible"] is True
    assert body["full_compatible"] is False
    assert body["field_availability"]["timestamp"] == {"available": False, "valid_frame_count": 0}
    assert body["validation_issues"][0]["field"] == "timestamp"
    assert ingestion.command.root_uri == "/tmp/data"


def test_model_catalog_is_available_without_a_checkpoint() -> None:
    client, _, _, _ = _client()
    with client:
        response = client.get("/api/models/catalog")

    assert response.status_code == 200
    detection = response.json()["tasks"][0]
    assert [family["family"] for family in detection["families"]] == ["YOLO", "DETR"]
    yolo, detr = detection["families"]
    yolo_versions_by_id = {version["version"]: version for version in yolo["versions"]}
    detr_versions_by_id = {version["version"]: version for version in detr["versions"]}
    assert yolo_versions_by_id["yolo11n"]["available"] is True
    assert yolo_versions_by_id["yolo11s"]["available"] is True
    assert yolo_versions_by_id["yolov6n"]["available"] is False
    assert detr_versions_by_id["detr"]["available"] is True
    assert detr_versions_by_id["rt-detr"]["available"] is False


def test_known_reference_build_transport_returns_status_without_embedding_vectors() -> None:
    known_reference = FakeKnownReferenceService()
    app = create_app(application_services=SimpleNamespace(known_reference_service=known_reference))
    with TestClient(app) as client:
        started = client.post("/api/datasets/reference/known-reference/builds", json={"current_dataset_id": "current"})
        completed = client.get("/api/datasets/reference/known-reference/builds/known-ref-build-api")
        missing = client.get("/api/datasets/reference/known-reference/builds/missing")

    assert started.status_code == 202
    assert started.json()["total_frames"] == 2
    assert known_reference.ran is True
    assert completed.status_code == 200
    assert completed.json()["state"] == "COMPLETED"
    assert "vector" not in str(completed.json())
    assert missing.status_code == 404


def test_model_verify_returns_structured_blocker_without_creating_state() -> None:
    client, _, _, _ = _client()
    with client:
        response = client.post(
            "/api/models/verify",
            json={"model_id": "unsupported", "checkpoint_ref": "C:/models/model.pt", "device": "CPU"},
        )

    assert response.status_code == 200
    assert response.json()["verified"] is False
    assert response.json()["blocker_code"] == "UNSUPPORTED_MODEL_ID"


def test_api_startup_uses_production_composition_without_model_loading(tmp_path) -> None:
    app = create_app(settings=Settings(database_url=f"sqlite:///{tmp_path / 'api.db'}"))

    with TestClient(app) as client:
        response = client.get("/api/health")
        services = app.state.application_services

    assert response.status_code == 200
    assert callable(services.run_service.create_run)
    assert callable(services.ingestion_service.index_dataset)


def test_bootstrap_accepts_canonical_sqlite_url_and_rejects_non_sqlite_urls() -> None:
    assert _database_path("sqlite:///./data/fleet_miner.db") == "./data/fleet_miner.db"

    with pytest.raises(ConfigurationError, match="DATABASE_URL must use a local sqlite"):
        _database_path("postgresql://user:password@localhost/fleet_miner")


def test_folder_index_command_does_not_require_manifest_column_mapping(tmp_path) -> None:
    from fleet_miner.application.bootstrap import DatasetIndexService
    from fleet_miner.application.ports import DatasetIndexCommand

    command = DatasetIndexCommand(
        name="folder dataset",
        root_uri=str(tmp_path),
        source_type="FOLDER",
        camera="FRONT",
        schema_version="1.0",
    )
    profile = DatasetIndexService.__new__(DatasetIndexService)._profile_for(command)

    assert profile["source_type"] == "folder"
    assert profile["source_options"] == {"mapping": {}}


def test_folder_revalidation_reuses_legacy_images_root_and_rejects_a_different_root(tmp_path) -> None:
    from fleet_miner.application.ports import DatasetIndexCommand

    dataset_root = tmp_path / "fleet"
    legacy_images = dataset_root / "images"
    legacy_images.mkdir(parents=True)
    Image.new("RGB", (2, 2)).save(legacy_images / "frame.png")
    different_root = tmp_path / "other-fleet"
    different_images = different_root / "images"
    different_images.mkdir(parents=True)
    Image.new("RGB", (2, 2)).save(different_images / "frame.png")
    app = create_app(settings=Settings(database_url=f"sqlite:///{tmp_path / 'api.db'}"))

    with TestClient(app) as client:
        service = app.state.application_services.ingestion_service
        saved = service.index_dataset(
            DatasetIndexCommand(
                name="saved-dataset", root_uri=str(legacy_images), source_type="FOLDER", camera="FRONT", schema_version="1.0",
                metadata_mapping={"profile_id": "developer-saved-dataset"},
            ),
            "test",
        )
        replay = client.post(
            "/api/datasets/index",
            json={"name": "saved-dataset", "root_uri": str(dataset_root), "source_type": "FOLDER", "camera": "FRONT", "schema_version": "1.0", "skip_invalid_items": True, "metadata_mapping": {"profile_id": "developer-saved-dataset"}},
        )
        conflict = client.post(
            "/api/datasets/index",
            json={"name": "saved-dataset", "root_uri": str(different_root), "source_type": "FOLDER", "camera": "FRONT", "schema_version": "1.0", "skip_invalid_items": True, "metadata_mapping": {"profile_id": "developer-saved-dataset"}},
        )

    assert saved.dataset.dataset_id == "saved-dataset"
    assert replay.status_code == 200
    assert replay.json()["dataset_id"] == "saved-dataset"
    assert conflict.status_code == 409


def test_run_endpoints_preserve_idempotency_and_status_contract() -> None:
    client, runs, _, _ = _client()
    headers = {"Idempotency-Key": "request-1", "X-Actor-Id": "demo-user"}
    with client:
        created = client.post("/api/runs", json=_create_request(), headers=headers)
        started = client.post("/api/runs/run-api/start", headers=headers)
        run = client.get("/api/runs/run-api", headers=headers)
        status = client.get("/api/runs/run-api/status", headers=headers)
        retried = client.post(
            "/api/runs/run-api/retry", json={"from_stage": "SCORING"}, headers=headers
        )

    assert created.status_code == 200
    assert runs.created_idempotency_key == "request-1"
    assert runs.created_command.model.model_id == "configured-model"
    assert started.status_code == 200
    assert runs.started == ("run-api", "demo-user", "request-1")
    assert run.json()["status"] == "queued"
    status_body = status.json()
    assert status_body == {
        "run_id": "run-api",
        "status": "failed",
        "current_stage": "SCORING",
        "processed": 4,
        "total": 10,
        "failed": 1,
        "percent": 40.0,
        "error": "configured scorer failed",
        "failed_stage": "SCORING",
        "retryable": True,
        "completed_stages": ["INGESTION", "QUALITY", "PERCEPTION", "EMBEDDING"],
        "stages": [
            {"code": "INGESTION", "status": "completed"},
            {"code": "QUALITY", "status": "completed"},
            {"code": "PERCEPTION", "status": "completed"},
            {"code": "EMBEDDING", "status": "completed"},
            {"code": "SCORING", "status": "failed"},
            {"code": "SELECTION", "status": "waiting"},
            {"code": "PERSISTENCE", "status": "waiting"},
        ],
        "revision": 3,
        "updated_at": status_body["updated_at"],
        "stage_progress": None,
        "overall_percent": None,
        "failure": None,
    }
    assert retried.status_code == 200
    assert runs.retried == ("run-api", "demo-user", "request-1", "SCORING")


def test_create_run_accepts_random_but_not_temporal_strategy() -> None:
    from fleet_miner.api.schemas import CreateRunRequest

    random_request = _create_request()
    random_request["selection"] = {**random_request["selection"], "strategy": "random", "config_version": "random-v1"}
    temporal_request = _create_request()
    temporal_request["selection"] = {**temporal_request["selection"], "strategy": "temporal"}

    assert CreateRunRequest.model_validate(random_request).selection.strategy is SelectionStrategy.RANDOM
    with pytest.raises(ValueError, match="RANDOM"):
        CreateRunRequest.model_validate(temporal_request)


def test_reviewer_cannot_create_or_start_runs() -> None:
    client, _, _, _ = _client()
    headers = {
        "Idempotency-Key": "reviewer-request",
        "X-Actor-Id": "react-demo-reviewer",
        "X-Actor-Role": "LABELING_MANAGER",
    }
    with client:
        assert client.post("/api/runs", json=_create_request(), headers=headers).status_code == 403
        assert client.post("/api/runs/run-api/start", headers=headers).status_code == 403


def test_preflight_returns_structured_readiness_without_creating_a_run() -> None:
    client, runs, _, preflight = _client()
    with client:
        response = client.post("/api/runs/preflight", json=_create_request())

    assert response.status_code == 200
    assert response.json()["blocking_reasons"] == ["UNSUPPORTED_MODEL_VERSION"]
    assert preflight.command is not None
    assert runs.created_command is None
