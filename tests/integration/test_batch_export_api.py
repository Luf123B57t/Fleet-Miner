from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from fleet_miner.api.main import create_app
from fleet_miner.application.batch import BatchService
from fleet_miner.application.batch_export import BatchExportService
from fleet_miner.storage.repositories import (
    AIOutputRepository,
    BatchRepository,
    ExportRepository,
    ReviewRepository,
    RunRepository,
)
from tests.unit.application.test_review import _context


def test_batch_lock_export_http_smoke(tmp_path) -> None:
    connection, review, run_id, dataset_id, frame_id = _context(tmp_path)
    batches = BatchRepository(connection)
    batch_service = BatchService(RunRepository(connection), AIOutputRepository(connection), ReviewRepository(connection), batches)
    export_service = BatchExportService(AIOutputRepository(connection), batches, ExportRepository(connection), tmp_path / "exports")
    app = create_app(application_services=SimpleNamespace(review_service=review, batch_service=batch_service, export_service=export_service))
    try:
        with TestClient(app) as client:
            headers = {"X-Actor-Id": "manager", "X-Actor-Role": "LABELING_MANAGER"}
            ensured = client.post(f"/api/runs/{run_id}/batch", headers=headers)
            assert ensured.status_code == 200
            batch_id = ensured.json()["batch_id"]
            assert ensured.json()["pending_count"] == 1
            blocked = client.post(f"/api/batches/{batch_id}/lock", headers={**headers, "Idempotency-Key": "lock-1"}, json={"confirmed": True, "expected_revision": ensured.json()["revision"]})
            assert blocked.status_code == 409
            saved = client.put(f"/api/runs/{run_id}/review/candidates/{frame_id}/decision", params={"dataset_id": dataset_id}, headers={**headers, "Idempotency-Key": "decision-1"}, json={"decision": "APPROVE", "expected_version": 0})
            assert saved.status_code == 200
            summary = client.get(f"/api/batches/{batch_id}/summary", headers=headers).json()
            locked = client.post(f"/api/batches/{batch_id}/lock", headers={**headers, "Idempotency-Key": "lock-2"}, json={"confirmed": True, "expected_revision": summary["revision"]})
            assert locked.status_code == 200
            preview = client.post(f"/api/batches/{batch_id}/exports/preview", headers=headers, json={"format": "JSON"})
            assert preview.status_code == 200 and preview.json()["item_count"] == 1
            created = client.post(f"/api/batches/{batch_id}/exports", headers={**headers, "Idempotency-Key": "export-1"}, json={"format": "JSON"})
            assert created.status_code == 201
            export_id = created.json()["export_id"]
            downloaded = client.get(f"/api/batches/{batch_id}/exports/{export_id}/download", headers=headers)
            assert downloaded.status_code == 200
            assert downloaded.content == client.get(f"/api/batches/{batch_id}/exports/{export_id}/download", headers=headers).content
            before_delete = client.get(f"/api/batches/{batch_id}/summary", headers=headers).json()
            forbidden = client.delete(f"/api/batches/{batch_id}/exports/{export_id}", headers={"X-Actor-Id": "engineer", "X-Actor-Role": "PERCEPTION_ENGINEER"})
            assert forbidden.status_code == 403
            deleted = client.delete(f"/api/batches/{batch_id}/exports/{export_id}", headers=headers)
            assert deleted.status_code == 200
            assert deleted.json() == {"batch_id": batch_id, "export_id": export_id, "deleted": True}
            assert client.get(f"/api/batches/{batch_id}/exports/{export_id}", headers=headers).status_code == 404
            after_delete = client.get(f"/api/batches/{batch_id}/summary", headers=headers).json()
            assert after_delete["status"] == "LOCKED"
            assert (after_delete["selected_count"], after_delete["approved_count"]) == (before_delete["selected_count"], before_delete["approved_count"])
    finally:
        connection.close()
