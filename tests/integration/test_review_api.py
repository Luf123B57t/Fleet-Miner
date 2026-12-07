from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from fleet_miner.api.main import create_app
from fleet_miner.application.shell import ShellReadService
from fleet_miner.application.selection_comparison import (
    DistributionSummary,
    HighValueCapture,
    OverlapSummary,
    SelectionComparisonResult,
    SelectionComparisonUnavailableError,
    SignalComparison,
    StrategyMetricValue,
)
from fleet_miner.domain.enums import SelectionStrategy
from fleet_miner.storage.repositories import DatasetRepository, RunRepository
from tests.unit.application.test_review import _context


class _ComparisonService:
    def compare(self, run_id: str, target: SelectionStrategy) -> SelectionComparisonResult:
        if run_id == "not-random":
            raise SelectionComparisonUnavailableError("Comparison hiện chỉ khả dụng cho lượt chạy Random baseline.")
        summary = DistributionSummary(2, .1, .2, .5, .8, .9)
        return SelectionComparisonResult(
            run_id=run_id, baseline_strategy=SelectionStrategy.RANDOM, target_strategy=target,
            top_k=2, candidate_pool_size=10,
            signals=(SignalComparison("U", .54, .79, 2, 2), SignalComparison("N", None, None, 0, 0), SignalComparison("R", .4, .5, 2, 2)),
            posthoc_batch_value=StrategyMetricValue(.4, .6, .2, 2, 2),
            value_distribution_baseline=summary, value_distribution_target=summary,
            high_value_capture=(HighValueCapture("U", True, .2, 2, 1, .5, 2, 1), HighValueCapture("N", False, .2, 0, 0, None, 0, None), HighValueCapture("R", True, .2, 2, 1, .5, 1, .5)),
            diversity=StrategyMetricValue(.42, .67, .25, 2, 2),
            overlap=OverlapSummary(1, 1, 1, 1 / 3, ("a",), ("b",), ("c",)),
            model_risk_distribution_baseline=None, model_risk_distribution_target=None,
            posthoc_value_is_selection_objective_for_target=target is SelectionStrategy.HYBRID,
            reused={"candidate_pool": True, "perception": True, "embedding": True, "scoring": True}, rerun=("selection", "comparison_metrics"),
        )


def test_review_http_read_detail_decide_and_replay(tmp_path) -> None:
    connection, service, run_id, dataset_id, frame_id = _context(tmp_path)
    app = create_app(application_services=SimpleNamespace(review_service=service))
    try:
        with TestClient(app) as client:
            headers = {"X-Actor-Id": "reviewer", "X-Actor-Role": "LABELING_MANAGER"}
            summary = client.get(f"/api/runs/{run_id}/review", headers=headers)
            assert summary.status_code == 200
            assert summary.json()["ready"] is True
            assert summary.json()["requested_top_k"] == 10
            page = client.get(f"/api/runs/{run_id}/review/candidates", headers=headers)
            assert page.status_code == 200
            assert page.json()["candidates"][0]["frame_id"] == frame_id
            evidence = page.json()["candidates"][0]["selection_evidence"]
            assert evidence["final_rank"] == 1
            assert evidence["rare_case"] == {"used": False, "normalized": None, "route": None}
            source = page.json()["candidates"][0]["artifacts"][0]
            assert page.json()["candidates"][0]["preview_available"] is True
            assert source["artifact_type"] == "source"
            assert source["available"] is True
            assert source["href"]
            detail = client.get(
                f"/api/runs/{run_id}/review/candidates/{frame_id}",
                params={"dataset_id": dataset_id},
                headers=headers,
            )
            assert detail.status_code == 200
            assert "image_uri" not in detail.json()["metadata"]
            assert detail.json()["segmentation_legend"] == []
            artifact = client.get(
                f"/api/runs/{run_id}/review/candidates/{frame_id}/artifacts/source",
                params={"dataset_id": dataset_id},
                headers=headers,
            )
            assert artifact.status_code == 200
            assert artifact.headers["content-type"] == "image/jpeg"
            assert artifact.content == b"not-a-real-image"
            assert str(tmp_path) not in artifact.text
            decision = client.put(
                f"/api/runs/{run_id}/review/candidates/{frame_id}/decision",
                params={"dataset_id": dataset_id},
                headers={**headers, "Idempotency-Key": "api-key-123456"},
                json={"decision": "APPROVE", "expected_version": 0},
            )
            assert decision.status_code == 200
            rejected = client.put(
                f"/api/runs/{run_id}/review/candidates/{frame_id}/decision",
                params={"dataset_id": dataset_id},
                headers={**headers, "Idempotency-Key": "api-decline-123456"},
                json={"decision": "REJECT", "reject_reason": "bad frame", "expected_version": 1},
            )
            assert rejected.status_code == 200
            deferred = client.put(
                f"/api/runs/{run_id}/review/candidates/{frame_id}/decision",
                params={"dataset_id": dataset_id},
                headers={**headers, "Idempotency-Key": "api-pending-123456"},
                json={"decision": "PENDING", "reject_reason": None, "note": "review later", "expected_version": 2},
            )
            assert deferred.status_code == 200
            assert deferred.json() == {**deferred.json(), "decision": "PENDING", "reject_reason": None, "note": "review later", "version": 3}
            invalid_pending = client.put(
                f"/api/runs/{run_id}/review/candidates/{frame_id}/decision",
                params={"dataset_id": dataset_id},
                headers={**headers, "Idempotency-Key": "api-pending-invalid-123456"},
                json={"decision": "PENDING", "reject_reason": "must not persist", "expected_version": 3},
            )
            assert invalid_pending.status_code == 422
            stale = client.put(
                f"/api/runs/{run_id}/review/candidates/{frame_id}/decision",
                params={"dataset_id": dataset_id},
                headers={**headers, "Idempotency-Key": "api-stale-123456"},
                json={"decision": "PENDING", "expected_version": 1},
            )
            assert stale.status_code == 409
            replay = client.put(
                f"/api/runs/{run_id}/review/candidates/{frame_id}/decision",
                params={"dataset_id": dataset_id},
                headers={**headers, "Idempotency-Key": "api-key-123456"},
                json={"decision": "APPROVE", "expected_version": 0},
            )
            assert replay.status_code == 200
            assert replay.json()["version"] == 1
            counts = client.get(f"/api/runs/{run_id}/review", headers=headers).json()
            assert counts["rejected_count"] == 0
            assert counts["reviewed_count"] == 0
            assert counts["pending_count"] == 1
    finally:
        connection.close()


def test_review_api_exposes_random_selection_evidence(tmp_path) -> None:
    connection, service, run_id, dataset_id, frame_id = _context(tmp_path)
    app = create_app(application_services=SimpleNamespace(review_service=service))
    try:
        connection.execute(
            "UPDATE run_configs SET config_json = ? WHERE config_id = 'config-1'",
            ('{"selection":{"strategy":"random","seed":42,"top_k":6}}',),
        )
        connection.execute(
            "UPDATE selection_results SET preselection_rank = 1, preselection_pool_size = 12, final_score = NULL, selection_route = 'RANDOM_UNIFORM'"
        )
        with TestClient(app) as client:
            response = client.get(
                f"/api/runs/{run_id}/review/candidates/{frame_id}", params={"dataset_id": dataset_id},
                headers={"X-Actor-Id": "reviewer", "X-Actor-Role": "LABELING_MANAGER"},
            )

        assert response.status_code == 200
        evidence = response.json()["candidate"]["selection_evidence"]
        assert evidence["strategy"] == "random"
        assert evidence["seed"] == 42
        assert evidence["requested_top_k"] == 6
        assert evidence["candidate_pool_size"] == 12
        assert evidence["sampling_probability"] == 0.5
    finally:
        connection.close()


def test_review_comparison_api_has_structured_response_and_rejects_invalid_targets(tmp_path) -> None:
    connection, service, run_id, _, _ = _context(tmp_path)
    app = create_app(application_services=SimpleNamespace(review_service=service, selection_comparison_service=_ComparisonService()))
    try:
        with TestClient(app) as client:
            response = client.post(f"/api/runs/{run_id}/review/comparisons", json={"strategy": "hybrid"})
            assert response.status_code == 200
            assert response.json()["reused"]["scoring"] is True
            assert response.json()["target_strategy"] == "hybrid"
            assert client.post(f"/api/runs/{run_id}/review/comparisons", json={"strategy": "random"}).status_code == 422
            assert client.post("/api/runs/not-random/review/comparisons", json={"strategy": "hybrid"}).status_code == 409
    finally:
        connection.close()


def test_review_api_blocks_nonterminal_and_keeps_missing_output_in_list(tmp_path) -> None:
    connection, service, run_id, _, _ = _context(tmp_path, status="RUNNING")
    app = create_app(application_services=SimpleNamespace(review_service=service))
    try:
        with TestClient(app) as client:
            response = client.get(f"/api/runs/{run_id}/review/candidates", headers={"X-Actor-Id": "reviewer"})
        assert response.status_code == 409
    finally:
        connection.close()


def test_run_history_api_includes_review_aggregate_fields(tmp_path) -> None:
    connection, service, run_id, _, _ = _context(tmp_path)
    shell_service = ShellReadService(DatasetRepository(connection), RunRepository(connection))
    app = create_app(application_services=SimpleNamespace(review_service=service, shell_service=shell_service))
    try:
        with TestClient(app) as client:
            response = client.get("/api/runs")

        assert response.status_code == 200
        review = next(run["review"] for run in response.json()["runs"] if run["run_id"] == run_id)
        assert review == {
            **review,
            "selected_count": 1,
            "reviewed_count": 0,
            "approved_count": 0,
            "rejected_count": 0,
            "pending_count": 1,
            "review_started_at": None,
            "review_updated_at": None,
        }
    finally:
        connection.close()

    connection, service, run_id, _, _ = _context(tmp_path / "missing-output", status="COMPLETED")
    app = create_app(application_services=SimpleNamespace(review_service=service))
    try:
        connection.execute("UPDATE run_frames SET raw_record_json = NULL WHERE run_id = ?", (run_id,))
        with TestClient(app) as client:
            response = client.get(f"/api/runs/{run_id}/review/candidates", headers={"X-Actor-Id": "reviewer"})
        assert response.status_code == 200
        assert response.json()["total"] == 1
        assert response.json()["candidates"][0]["canonical_output_available"] is False
    finally:
        connection.close()
