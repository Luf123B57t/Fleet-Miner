"""Contract tests for authoritative canonical pipeline artifacts."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import pytest

from fleet_miner.domain.models import CanonicalAIOutput
from fleet_miner.storage.artifacts import (
    PipelineArtifactCollisionError,
    PipelineArtifactError,
    PipelineArtifactWriter,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/ai_output_valid.json"


def _record(*, frame_id: str = "frame-001", rank: int = 1) -> dict[str, object]:
    record = json.loads(FIXTURE.read_text(encoding="utf-8"))
    record["frame"]["frame_id"] = frame_id
    record["frame"]["native_id"] = f"native-{frame_id}"
    record["selection"]["rank"] = rank
    return record


def test_jsonl_and_derived_csv_are_canonical_deterministic_and_round_trip(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(tmp_path)
    later = _record(frame_id="frame-z", rank=2)
    first = _record(frame_id="frame-a", rank=1)

    result = writer.write((later, first))
    restored = writer.read_jsonl(result.jsonl_path)
    jsonl = result.jsonl_path.read_text(encoding="utf-8")
    csv_text = result.csv_path.read_text(encoding="utf-8")

    assert result.record_count == 2
    assert result.round_trip_validated
    assert result.jsonl_sha256 == hashlib.sha256(result.jsonl_path.read_bytes()).hexdigest()
    assert result.csv_sha256 == hashlib.sha256(result.csv_path.read_bytes()).hexdigest()
    assert [record.frame.frame_id for record in restored] == ["frame-a", "frame-z"]
    assert [record.model_dump(mode="json") for record in restored] == [
        CanonicalAIOutput.model_validate(first).model_dump(mode="json"),
        CanonicalAIOutput.model_validate(later).model_dump(mode="json"),
    ]
    assert first["selection"]["reason_codes"][0] in jsonl
    assert '"vector"' not in jsonl
    assert "reason_codes" in csv_text
    assert writer.write((first, later)) == result


def test_invalid_nan_and_non_selected_records_are_rejected(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(tmp_path)
    invalid = _record()
    invalid["scores"]["uncertainty"]["raw"] = math.nan
    with pytest.raises(PipelineArtifactError, match="not canonical"):
        writer.write((invalid,))

    non_selected = _record()
    non_selected["selection"] = {"status": "NOT_SELECTED", "selected": False, "reason_codes": []}
    with pytest.raises(PipelineArtifactError, match="selected"):
        writer.write((non_selected,))


def test_artifacts_preserve_null_novelty_and_leave_csv_fields_blank(tmp_path: Path) -> None:
    record = _record()
    record["scores"]["novelty"] = None

    result = PipelineArtifactWriter(tmp_path).write((record,))

    assert '"novelty":null' in result.jsonl_path.read_text(encoding="utf-8")
    csv_row = next(csv.DictReader(result.csv_path.read_text(encoding="utf-8").splitlines()))
    assert csv_row["novelty_raw"] == ""
    assert csv_row["novelty_normalized"] == ""


def test_artifacts_preserve_null_rarity_and_leave_csv_fields_blank(tmp_path: Path) -> None:
    record = _record()
    record["scores"]["rarity"] = None

    result = PipelineArtifactWriter(tmp_path).write((record,))

    assert '"rarity":null' in result.jsonl_path.read_text(encoding="utf-8")
    csv_row = next(csv.DictReader(result.csv_path.read_text(encoding="utf-8").splitlines()))
    assert csv_row["rarity_raw"] == ""
    assert csv_row["rarity_normalized"] == ""


def test_raw_embedding_vectors_are_rejected_even_when_hidden_in_nested_metadata(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(tmp_path)
    leaky = _record()
    leaky["frame"]["metadata"] = {"upstream": {"embedding_vector": [0.1, 0.2, 0.3]}}

    with pytest.raises(PipelineArtifactError, match="raw embedding vector"):
        writer.write((leaky,))


def test_collision_is_safe_and_failed_temp_write_publishes_no_final_artifact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writer = PipelineArtifactWriter(tmp_path)
    record = _record()
    result = writer.write((record,))
    changed = copy.deepcopy(record)
    changed["selection"]["final_score"] = 0.123
    with pytest.raises(PipelineArtifactCollisionError):
        writer.write((changed,))
    assert result.jsonl_path.exists() and result.csv_path.exists()

    failing = PipelineArtifactWriter(tmp_path / "failed")
    original = failing._write_temp
    calls = 0

    def fail_second(suffix: str, payload: bytes) -> Path:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("disk full")
        return original(suffix, payload)

    monkeypatch.setattr(failing, "_write_temp", fail_second)
    with pytest.raises(OSError, match="disk full"):
        failing.write((_record(frame_id="frame-fail"),))
    assert not list((tmp_path / "failed").glob("*.jsonl"))
    assert not list((tmp_path / "failed").glob("*.csv"))
