"""Pipeline artifact persistence contract.

Verifies the real ``PipelineArtifactWriter`` / ``PipelineArtifactService``
against the existing canonical-output fixtures under
``tests/fixtures``: deterministic JSONL + CSV round trip, collision handling,
and the explicit-identity requirement for an empty selection. No model,
network, or SQLite — only the filesystem, scoped to ``tmp_path``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fleet_miner.application.artifact_service import PipelineArtifactService
from fleet_miner.domain.models import CanonicalAIOutput
from fleet_miner.storage.artifacts import (
    PipelineArtifactCollisionError,
    PipelineArtifactError,
    PipelineArtifactWriter,
)

FIXTURE_FILE = Path(__file__).resolve().parents[1] / "fixtures" / "ai_output_valid.json"


def _load_fixture_record() -> dict:
    return json.loads(FIXTURE_FILE.read_text(encoding="utf-8"))


def test_write_round_trips_a_single_canonical_record(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(workspace=tmp_path)
    record = _load_fixture_record()

    result = writer.write([record])

    assert result.record_count == 1
    assert result.round_trip_validated is True
    assert result.jsonl_path.exists()
    assert result.csv_path.exists()

    read_back = writer.read_jsonl(result.jsonl_path)
    assert len(read_back) == 1
    assert isinstance(read_back[0], CanonicalAIOutput)
    assert read_back[0].provenance.run_id == "run_test_001"


def test_write_derives_identity_from_record_provenance_when_not_given(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(workspace=tmp_path)
    record = _load_fixture_record()

    result = writer.write([record])

    assert "run_test_001" in result.jsonl_path.name
    assert result.jsonl_path.suffix == ".jsonl"
    assert result.csv_path.suffix == ".csv"


def test_write_is_idempotent_for_identical_content(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(workspace=tmp_path)
    record = _load_fixture_record()

    first = writer.write([record])
    second = writer.write([record])

    assert first.jsonl_sha256 == second.jsonl_sha256
    assert first.csv_sha256 == second.csv_sha256
    assert first.jsonl_path == second.jsonl_path


def test_strong_verifier_rejects_csv_field_change_with_same_header_and_count(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(workspace=tmp_path)
    result = writer.write([_load_fixture_record()])
    csv_text = result.csv_path.read_text(encoding="utf-8")
    result.csv_path.write_text(csv_text.replace("run_test_001", "tampered", 1), encoding="utf-8")
    with pytest.raises(PipelineArtifactError, match="CSV artifact does not match"):
        writer.verify_artifact_pair(result.jsonl_path, result.csv_path)


def test_strong_verifier_rejects_noncanonical_csv(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(workspace=tmp_path)
    result = writer.write([_load_fixture_record()])
    result.csv_path.write_text("totally,corrupt\n1,2\n", encoding="utf-8")
    with pytest.raises(PipelineArtifactError, match="CSV artifact does not match"):
        writer.verify_artifact_pair(result.jsonl_path, result.csv_path)


def test_write_rejects_a_colliding_identity_with_different_content(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(workspace=tmp_path)
    record = _load_fixture_record()
    writer.write([record])

    changed = json.loads(json.dumps(record))
    changed["frame"]["frame_id"] = "a-different-frame-id-not-in-first-write"

    with pytest.raises(PipelineArtifactCollisionError):
        writer.write([changed])


def test_write_rejects_mismatched_run_id_across_records(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(workspace=tmp_path)
    record_a = _load_fixture_record()
    record_b = json.loads(json.dumps(record_a))
    record_b["provenance"]["run_id"] = "a-different-run-id"

    with pytest.raises(PipelineArtifactError):
        writer.write([record_a, record_b])


def test_write_rejects_config_version_mismatch_with_canonical_records(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(workspace=tmp_path)
    record = _load_fixture_record()

    with pytest.raises(PipelineArtifactError, match="config_version does not match canonical records"):
        writer.write(
            [record],
            run_id=record["provenance"]["run_id"],
            config_version="hybrid-v1",
            schema_version=record["provenance"]["schema_version"],
        )


def test_empty_selection_requires_explicit_identity(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(workspace=tmp_path)

    with pytest.raises(PipelineArtifactError):
        writer.write([])


def test_empty_selection_with_explicit_identity_writes_header_only_artifacts(tmp_path: Path) -> None:
    writer = PipelineArtifactWriter(workspace=tmp_path)

    result = writer.write([], run_id="run-empty", config_version="v1.0", schema_version="2.0.0")

    assert result.record_count == 0
    assert writer.read_jsonl(result.jsonl_path) == ()
    csv_text = result.csv_path.read_text(encoding="utf-8")
    assert csv_text.strip() != ""  # header row only


# ---------------------------------------------------------------------------
# PipelineArtifactService — application-layer coordination
# ---------------------------------------------------------------------------


class FakeSelectedOutputReader:
    """Stands in for persisted selection output for one run."""

    def __init__(self, records: list[dict]) -> None:
        self._records = records

    def list_selected_outputs(self, run_id: str) -> list[dict]:
        return [r for r in self._records if r["provenance"]["run_id"] == run_id]


def test_artifact_service_writes_selected_outputs_for_a_run(tmp_path: Path) -> None:
    record = _load_fixture_record()
    reader = FakeSelectedOutputReader([record])
    writer = PipelineArtifactWriter(workspace=tmp_path)
    service = PipelineArtifactService(reader, writer)

    result = service.create_for_run("run_test_001")

    assert result.record_count == 1


def test_artifact_service_requires_explicit_identity_for_a_run_with_no_selected_outputs(
    tmp_path: Path,
) -> None:
    reader = FakeSelectedOutputReader([])
    writer = PipelineArtifactWriter(workspace=tmp_path)
    service = PipelineArtifactService(reader, writer)

    with pytest.raises(PipelineArtifactError):
        service.create_for_run("run-with-nothing-selected")


def test_artifact_service_allows_empty_run_with_explicit_identity(tmp_path: Path) -> None:
    reader = FakeSelectedOutputReader([])
    writer = PipelineArtifactWriter(workspace=tmp_path)
    service = PipelineArtifactService(reader, writer)

    result = service.create_for_run(
        "run-with-nothing-selected", config_version="v1.0", schema_version="2.0.0"
    )

    assert result.record_count == 0
