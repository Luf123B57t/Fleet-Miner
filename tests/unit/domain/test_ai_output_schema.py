import copy
import json
from pathlib import Path

import pytest
from jsonschema import ValidationError as JsonSchemaValidationError
from jsonschema import validate
from pydantic import ValidationError as PydanticValidationError

from fleet_miner.domain.models import (
    AIOutputModel,
    FrameRecord,
    SelectionRun,
)
import fleet_miner.domain.models as domain_models

ROOT = Path(__file__).resolve().parents[3]
SCHEMA_PATH = ROOT / "src/fleet_miner/domain/ai_output.schema.json"
FIXTURE_PATH = ROOT / "tests/fixtures/ai_output_valid.json"


@pytest.fixture
def schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def valid_data() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def assert_rejected_by_contract(data: dict, schema: dict) -> None:
    with pytest.raises(JsonSchemaValidationError):
        validate(instance=data, schema=schema)
    with pytest.raises(PydanticValidationError):
        AIOutputModel.model_validate(data)


def test_valid_fixture_validates_with_schema_and_model(schema: dict, valid_data: dict) -> None:
    validate(instance=valid_data, schema=schema)
    assert AIOutputModel.model_validate(valid_data).frame.dataset_id == "dataset_nuscenes_mini"


def test_v2_contract_rejects_missing_perception_output(schema: dict, valid_data: dict) -> None:
    invalid_data = copy.deepcopy(valid_data)
    del invalid_data["perception_output"]
    assert_rejected_by_contract(invalid_data, schema)


def test_foundation_public_models_remain_importable() -> None:
    assert all((FrameRecord, SelectionRun))
    assert not hasattr(domain_models, "CanonicalFrameRecord")


def test_dataset_id_is_required(schema: dict, valid_data: dict) -> None:
    invalid_data = copy.deepcopy(valid_data)
    del invalid_data["frame"]["dataset_id"]
    assert_rejected_by_contract(invalid_data, schema)


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_confidence_must_be_in_range(schema: dict, valid_data: dict, confidence: float) -> None:
    invalid_data = copy.deepcopy(valid_data)
    invalid_data["predictions"][0]["confidence"] = confidence
    assert_rejected_by_contract(invalid_data, schema)


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_normalized_score_must_be_in_range(schema: dict, valid_data: dict, score: float) -> None:
    invalid_data = copy.deepcopy(valid_data)
    invalid_data["scores"]["uncertainty"]["normalized"] = score
    assert_rejected_by_contract(invalid_data, schema)


def test_bbox_must_contain_four_values(schema: dict, valid_data: dict) -> None:
    invalid_data = copy.deepcopy(valid_data)
    invalid_data["predictions"][0]["bbox"] = [10.0, 20.0, 100.0]
    assert_rejected_by_contract(invalid_data, schema)


def test_embedding_dimension_must_be_positive(schema: dict, valid_data: dict) -> None:
    invalid_data = copy.deepcopy(valid_data)
    invalid_data["embedding"]["dimension"] = 0
    assert_rejected_by_contract(invalid_data, schema)


def test_selected_frame_requires_reason_codes(schema: dict, valid_data: dict) -> None:
    invalid_data = copy.deepcopy(valid_data)
    invalid_data["selection"]["reason_codes"] = []
    assert_rejected_by_contract(invalid_data, schema)


def test_selection_status_must_match_selected_flag(schema: dict, valid_data: dict) -> None:
    invalid_data = copy.deepcopy(valid_data)
    invalid_data["selection"]["selected"] = False
    assert_rejected_by_contract(invalid_data, schema)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_model_rejects_non_finite_numbers(valid_data: dict, value: float) -> None:
    invalid_data = copy.deepcopy(valid_data)
    invalid_data["scores"]["uncertainty"]["raw"] = value
    with pytest.raises(PydanticValidationError):
        AIOutputModel.model_validate(invalid_data)


def test_strict_contract_rejects_additional_fields(schema: dict, valid_data: dict) -> None:
    invalid_data = copy.deepcopy(valid_data)
    invalid_data["processing"]["unsupported"] = "value"
    assert_rejected_by_contract(invalid_data, schema)
