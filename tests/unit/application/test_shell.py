"""Gate 10 persisted History/Dataset read-model coverage."""

from pathlib import Path

from fleet_miner.application.shell import ShellReadService
from fleet_miner.application.ports import ReviewDecisionCommand
from fleet_miner.domain.enums import ReviewDecision, SelectionStrategy
from fleet_miner.storage.database import connect_database, initialize_database
from fleet_miner.storage.repositories import DatasetRepository, RunRepository
from tests.unit.application.test_review import _context


def _service(tmp_path: Path) -> ShellReadService:
    path = tmp_path / "shell.sqlite"
    initialize_database(path)
    connection = connect_database(path)
    datasets = DatasetRepository(connection)
    datasets.create_dataset("dataset-a", "Dataset A", "file:///private/secret/images", dataset_type="FOLDER")
    datasets.create_dataset("dataset-b", "Dataset B", "file:///private/secret/other", dataset_type="FOLDER")
    runs = RunRepository(connection)
    runs.create_run_config("config-a", "v1", "hash-a", {"selection": {"top_k": 4, "strategy": "hybrid"}})
    runs.create_run_config("config-b", "v1", "hash-b", {"selection": {"top_k": 8, "strategy": "not-a-strategy"}})
    runs.create_run("run-a", "dataset-a", "config-a", model_name="YOLO", model_version="v11", encoder_name="e", encoder_version="v1", status="COMPLETED")
    runs.create_run("run-b", "dataset-b", "config-b", model_name="DETR", model_version="detr", encoder_name="e", encoder_version="v1", status="RUNNING")
    return ShellReadService(datasets, runs)


def test_history_is_persisted_ordered_and_projects_config(tmp_path: Path) -> None:
    service = _service(tmp_path)
    page = service.list_runs()
    assert page.total == 2
    assert [row.run_id for row in page.runs] == ["run-a", "run-b"]
    assert page.runs[0].top_k == 4
    assert page.runs[0].strategy is SelectionStrategy.HYBRID
    assert page.runs[1].strategy is None
    assert page.runs[1].review.available is False


def test_dataset_read_model_redacts_source_path_and_supports_detail(tmp_path: Path) -> None:
    service = _service(tmp_path)
    page = service.list_datasets()
    assert [row.dataset_id for row in page.datasets] == ["dataset-a", "dataset-b"]
    assert "private" not in page.datasets[0].source_descriptor
    assert service.get_dataset("dataset-a").frame_count == 0


def test_history_review_aggregate_uses_latest_decision_only(tmp_path: Path) -> None:
    connection, review, run_id, dataset_id, frame_id = _context(tmp_path)
    service = ShellReadService(DatasetRepository(connection), RunRepository(connection))
    try:
        initial = service.list_runs().runs[0].review
        assert (initial.selected_count, initial.reviewed_count, initial.pending_count) == (1, 0, 1)
        assert initial.review_started_at is None and initial.review_updated_at is None
        review.save_decision(run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, actor_id="reviewer", idempotency_key="first", command=ReviewDecisionCommand(run_id=run_id, dataset_id=dataset_id, batch_id="", decision=ReviewDecision.APPROVE, expected_version=0))
        review.save_decision(run_id=run_id, dataset_id=dataset_id, frame_id=frame_id, actor_id="reviewer", idempotency_key="second", command=ReviewDecisionCommand(run_id=run_id, dataset_id=dataset_id, batch_id="", decision=ReviewDecision.REJECT, reject_reason="bad", expected_version=1))
        aggregate = service.list_runs().runs[0].review
        assert (aggregate.selected_count, aggregate.reviewed_count, aggregate.approved_count, aggregate.rejected_count, aggregate.pending_count) == (1, 1, 0, 1, 0)
        assert aggregate.review_started_at is not None and aggregate.review_updated_at is not None
    finally:
        connection.close()
