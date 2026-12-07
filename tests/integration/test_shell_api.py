"""HTTP transport coverage for Gate 10 read-only shell routes."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from fleet_miner.api.main import create_app
from fleet_miner.application.shell import ShellReadService
from fleet_miner.storage.database import connect_database, initialize_database
from fleet_miner.storage.repositories import DatasetRepository, RunRepository


def test_history_and_dataset_get_routes_are_read_only(tmp_path) -> None:
    database_path = tmp_path / "shell-api.sqlite"
    initialize_database(database_path)
    connection = connect_database(database_path)
    datasets = DatasetRepository(connection)
    datasets.create_dataset("dataset-1", "Dataset", "file:///private/images", dataset_type="FOLDER")
    shell = ShellReadService(datasets, RunRepository(connection))
    app = create_app(application_services=SimpleNamespace(shell_service=shell))

    with TestClient(app) as client:
        history = client.get("/api/runs")
        dataset_page = client.get("/api/datasets")
        detail = client.get("/api/datasets/dataset-1")
        missing = client.get("/api/datasets/missing")

    assert history.status_code == 200
    assert history.json() == {"offset": 0, "limit": 25, "total": 0, "runs": []}
    assert dataset_page.status_code == 200
    assert dataset_page.json()["datasets"][0]["source_descriptor"] == "FOLDER:images"
    assert detail.status_code == 200
    assert missing.status_code == 404
