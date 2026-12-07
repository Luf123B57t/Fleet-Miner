"""Integration coverage for the separate pre-review pipeline artifact service."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from fleet_miner.application.artifact_service import PipelineArtifactService
from fleet_miner.storage.artifacts import PipelineArtifactError, PipelineArtifactWriter

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/ai_output_valid.json"


class FakeSelectedOutputRepository:
    def __init__(self, records: list[dict[str, object]]) -> None:
        self.records = records
        self.requested_run_ids: list[str] = []

    def list_selected_outputs(self, run_id: str) -> list[dict[str, object]]:
        self.requested_run_ids.append(run_id)
        return [record for record in self.records if record["selection"]["selected"]]


def _record(frame_id: str, *, selected: bool, rank: int | None) -> dict[str, object]:
    record = json.loads(FIXTURE.read_text(encoding="utf-8"))
    record["frame"]["frame_id"] = frame_id
    record["frame"]["native_id"] = f"native-{frame_id}"
    if selected:
        record["selection"]["selected"] = True
        record["selection"]["status"] = "SELECTED"
        record["selection"]["rank"] = rank
    else:
        record["selection"] = {"status": "NOT_SELECTED", "selected": False, "reason_codes": []}
    return record


def test_run_selected_artifact_excludes_non_selected_record_and_preserves_reason_codes(tmp_path: Path) -> None:
    selected = _record("frame-selected", selected=True, rank=1)
    non_selected = _record("frame-not-selected", selected=False, rank=None)
    repository = FakeSelectedOutputRepository([non_selected, selected])
    service = PipelineArtifactService(repository, PipelineArtifactWriter(tmp_path))

    result = service.create_for_run(selected["provenance"]["run_id"])
    payload = result.jsonl_path.read_text(encoding="utf-8")

    assert repository.requested_run_ids == [selected["provenance"]["run_id"]]
    assert result.record_count == 1
    assert "frame-selected" in payload
    assert "frame-not-selected" not in payload
    assert selected["selection"]["reason_codes"][0] in payload


def test_empty_selection_is_explicit_and_can_be_emitted_with_identity(tmp_path: Path) -> None:
    service = PipelineArtifactService(FakeSelectedOutputRepository([]), PipelineArtifactWriter(tmp_path))
    with pytest.raises(PipelineArtifactError, match="empty selected output"):
        service.create_for_run("run-empty")

    result = service.create_for_run("run-empty", config_version="config-v1", schema_version="2.0.0")
    assert result.record_count == 0
    assert result.jsonl_path.read_text(encoding="utf-8") == ""
    assert result.csv_path.read_text(encoding="utf-8").startswith("run_id,")
