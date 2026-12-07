"""Validation coverage using the public model and schema."""

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
from jsonschema import ValidationError as JsonSchemaValidationError
from jsonschema import validate
from pydantic import ValidationError

from fleet_miner.domain.models import CanonicalAIOutput

ROOT = Path(__file__).resolve().parents[2]
VALID_FIXTURE_PATH = ROOT / "tests/fixtures/ai_output_valid.json"
SEGMENTATION_FIXTURE_PATH = ROOT / "tests/fixtures/ai_output_segmentation_valid.json"
DEPTH_FIXTURE_PATH = ROOT / "tests/fixtures/ai_output_depth_valid.json"
INVALID_FIXTURE_PATH = ROOT / "tests/fixtures/ai_output_invalid_cases.jsonl"
SCHEMA_PATH = ROOT / "src/fleet_miner/domain/ai_output.schema.json"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_invalid_cases() -> list[dict[str, Any]]:
    return [json.loads(line) for line in INVALID_FIXTURE_PATH.read_text(encoding="utf-8").splitlines() if line]


def _resolve_parent(payload: dict[str, Any], path: str) -> tuple[dict[str, Any] | list[Any], str | int]:
    parts = path.split(".")
    current: dict[str, Any] | list[Any] = payload
    for part in parts[:-1]:
        current = current[int(part)] if isinstance(current, list) else current[part]
    leaf = int(parts[-1]) if isinstance(current, list) else parts[-1]
    return current, leaf


def _apply_mutations(payload: dict[str, Any], mutations: list[dict[str, Any]]) -> dict[str, Any]:
    result = copy.deepcopy(payload)
    for mutation in mutations:
        parent, leaf = _resolve_parent(result, mutation["path"])
        if mutation["action"] == "delete":
            del parent[leaf]
        else:
            parent[leaf] = mutation["value"]
    return result


@pytest.mark.parametrize("case", _load_invalid_cases(), ids=lambda case: case["case_id"])
def test_invalid_canonical_fixture_cases_fail_public_model_and_schema(case: dict[str, Any]) -> None:
    payload = _apply_mutations(_load_json(VALID_FIXTURE_PATH), case["mutations"])
    schema = _load_json(SCHEMA_PATH)

    with pytest.raises(ValidationError) as model_error:
        CanonicalAIOutput.model_validate(payload)
    with pytest.raises(JsonSchemaValidationError):
        validate(instance=payload, schema=schema)

    expected_error = case["expected_error"].replace("_", " ")
    assert expected_error in str(model_error.value).lower().replace("_", " ")


@pytest.mark.parametrize("invalid_value", [math.nan, math.inf, -math.inf])
def test_nonfinite_canonical_score_is_rejected(invalid_value: float) -> None:
    payload = _load_json(VALID_FIXTURE_PATH)
    payload["scores"]["uncertainty"]["raw"] = invalid_value

    with pytest.raises(ValidationError):
        CanonicalAIOutput.model_validate(payload)


def test_valid_no_detection_and_failure_records_remain_explicit() -> None:
    payload = _load_json(VALID_FIXTURE_PATH)
    payload["frame"]["scene"] = None
    payload["frame"]["timestamp"] = None
    payload["predictions"] = []
    payload["perception_output"]["instances"] = []
    payload["uncertainty_result"] = {
        "task_type": "detection",
        "method": "detection_entropy",
        "status": "no_detection",
        "components": {},
    }
    if payload.get("scores") is not None:
        payload["scores"]["uncertainty"] = None
    payload["selection"] = {"status": "NOT_SELECTED", "selected": False, "reason_codes": []}
    payload["processing"] = {
        "status": "FAILED",
        "error_code": "DETECTOR_TIMEOUT",
        "error_message": "detector did not respond",
        "failed_stage": "perception",
        "retryable": True,
        "retry_count": 2,
    }

    restored = CanonicalAIOutput.model_validate(payload).model_dump(mode="json")

    assert restored["predictions"] == []
    assert restored["processing"]["failed_stage"] == "perception"
    assert restored["processing"]["retry_count"] == 2


def test_v2_task_specific_contract_errors_are_rejected() -> None:
    payload = _load_json(VALID_FIXTURE_PATH)
    payload["perception_output"] = {
        "task_type": "segmentation",
        "mask_ref": {"uri": "file:///mask.png", "artifact_type": "mask"},
        "height": 10,
        "width": 10,
    }
    payload["predictions"] = []
    with pytest.raises(ValidationError):
        CanonicalAIOutput.model_validate(payload)


@pytest.mark.parametrize(
    ("fixture_path", "mutation"),
    [
        (SEGMENTATION_FIXTURE_PATH, ("perception_output.mask_ref.uri", "")),
        (DEPTH_FIXTURE_PATH, ("perception_output.depth_map_ref", None)),
    ],
)
def test_invalid_dense_artifact_contracts_are_rejected(
    fixture_path: Path, mutation: tuple[str, object]
) -> None:
    payload = _load_json(fixture_path)
    parent, leaf = _resolve_parent(payload, mutation[0])
    parent[leaf] = mutation[1]
    schema = _load_json(SCHEMA_PATH)

    with pytest.raises(ValidationError):
        CanonicalAIOutput.model_validate(payload)
    with pytest.raises(JsonSchemaValidationError):
        validate(instance=payload, schema=schema)

    payload = _load_json(VALID_FIXTURE_PATH)
    payload["uncertainty_result"]["status"] = "not-a-status"
    with pytest.raises(ValidationError):
        CanonicalAIOutput.model_validate(payload)
