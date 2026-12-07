"""Static signal contract checks for task-aware model risk."""

import json
from pathlib import Path

from fleet_miner.domain.models import CanonicalAIOutput


def test_schema_separates_task_specific_uncertainty_from_novelty_and_rarity() -> None:
    schema = json.loads(
        (Path(__file__).resolve().parents[2] / "src/fleet_miner/domain/ai_output.schema.json").read_text(encoding="utf-8")
    )
    definitions = schema["definitions"]
    assert "uncertainty_result" in definitions
    assert "uncertainty_result" in schema["properties"]
    assert "novelty" in definitions["scores"]["properties"]
    assert "rarity" in definitions["scores"]["properties"]


def test_canonical_scores_accept_null_novelty() -> None:
    root = Path(__file__).resolve().parents[2]
    schema = json.loads((root / "src/fleet_miner/domain/ai_output.schema.json").read_text(encoding="utf-8"))
    record = json.loads((root / "tests/fixtures/ai_output_valid.json").read_text(encoding="utf-8"))
    record["scores"]["novelty"] = None

    CanonicalAIOutput.model_validate(record)
    import jsonschema

    jsonschema.validate(record, schema)
