import pytest
from pydantic import ValidationError

from fleet_miner.api.main import app
from fleet_miner.api.schemas import SoftQuotaRequest


@pytest.mark.asyncio
async def test_health_contract(client):
    response = await client.get("/api/health")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "fleet-miner"
    assert "version" in data
    assert set(data) == {"status", "service", "version"}


def test_current_run_contract_uses_t026_route() -> None:
    paths = {route.path for route in app.routes}

    assert "/api/runs" in paths
    assert "/api/v1/runs" not in paths


def test_health_contract_uses_only_the_canonical_path() -> None:
    paths = {route.path for route in app.routes}

    assert "/api/health" in paths
    assert "/health" not in paths


def test_legacy_integrations_placeholder_is_not_current_contract() -> None:
    paths = {route.path for route in app.routes}

    assert "/api/v1/integrations" not in paths


def test_runtime_openapi_schema_is_available() -> None:
    schema = app.openapi()

    assert schema["openapi"].startswith("3.")
    assert schema["info"]["title"] == "Fleet Miner API"
    assert schema["paths"]


def test_runtime_openapi_operation_ids_are_unique() -> None:
    operation_ids = [
        operation["operationId"]
        for path_item in app.openapi()["paths"].values()
        for method, operation in path_item.items()
        if method in {"get", "post", "put", "patch", "delete"}
        and isinstance(operation, dict)
        and operation.get("operationId")
    ]

    assert len(operation_ids) == len(set(operation_ids))


def test_runtime_openapi_contains_critical_product_paths() -> None:
    paths = app.openapi()["paths"]

    assert "/api/health" in paths
    assert "/api/datasets" in paths
    assert "/api/runs" in paths
    assert "/api/runs/{run_id}/review" in paths
    assert "/api/runs/{run_id}/review/comparisons" in paths
    assert "/api/labeling/providers" in paths


def test_runtime_openapi_uses_canonical_health_path() -> None:
    paths = app.openapi()["paths"]

    assert "/api/health" in paths
    assert "/health" not in paths


def test_runtime_openapi_exposes_component_schemas() -> None:
    components = app.openapi()["components"]

    assert components["schemas"]


def test_soft_quota_cluster_minimum_matches_core_contract() -> None:
    with pytest.raises(ValidationError):
        SoftQuotaRequest(cluster_min_per_target_cluster=0)
