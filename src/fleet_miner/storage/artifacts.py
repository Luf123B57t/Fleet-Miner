"""Filesystem writer for canonical, pre-review pipeline artifacts.

This is deliberately separate from approved-batch export.  Its authoritative
payload is a deterministic JSONL stream of ``CanonicalAIOutput`` records; CSV
is a readable projection of those same validated records.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from fleet_miner.domain.models import CanonicalAIOutput

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_RAW_VECTOR_KEYS = frozenset(
    {
        "vector",
        "vectors",
        "embedding_vector",
        "embedding_vectors",
        "embedding_values",
        "raw_embedding",
        "raw_embeddings",
        "raw_vector",
        "feature_vector",
    }
)
_CSV_FIELDS = (
    "run_id",
    "config_version",
    "dataset_id",
    "frame_id",
    "scene",
    "timestamp",
    "camera_channel",
    "processing_status",
    "perception_task",
    "model_id",
    "model_family",
    "model_name",
    "model_version",
    "checkpoint_ref",
    "config_hash",
    "encoder_name",
    "encoder_version",
    "uncertainty_method",
    "uncertainty_status",
    "uncertainty_raw",
    "uncertainty_normalized",
    "novelty_raw",
    "novelty_normalized",
    "rarity_raw",
    "rarity_normalized",
    "base_priority_score",
    "selection_status",
    "selected",
    "rank",
    "final_score",
    "cluster_id",
    "reason_codes",
    "duplicate_status",
    "temporal_status",
)


class PipelineArtifactError(ValueError):
    """Base error for invalid canonical pipeline artifact operations."""


class PipelineArtifactCollisionError(PipelineArtifactError):
    """Raised instead of overwriting a non-identical pipeline artifact."""


@dataclass(frozen=True, slots=True)
class PipelineArtifactResult:
    jsonl_path: Path
    csv_path: Path
    schema_version: str
    record_count: int
    jsonl_sha256: str
    csv_sha256: str
    round_trip_validated: bool


@dataclass(frozen=True, slots=True)
class PipelineArtifactVerification:
    """Evidence returned by the public artifact verifier."""

    jsonl_path: Path
    csv_path: Path
    record_count: int
    run_id: str
    config_version: str
    schema_version: str
    jsonl_sha256: str
    csv_sha256: str
    round_trip_validated: bool
    csv_projection_validated: bool
    semantic_records_validated: bool


class PipelineArtifactWriter:
    """Write validated canonical records to an application-owned workspace."""

    def __init__(self, workspace: Path | str = Path("artifacts") / "pipeline") -> None:
        self.workspace = Path(workspace)

    def write(
        self,
        records: Sequence[CanonicalAIOutput | Mapping[str, Any]],
        *,
        run_id: str | None = None,
        config_version: str | None = None,
        schema_version: str | None = None,
    ) -> PipelineArtifactResult:
        """Validate, deterministically serialize, and atomically publish artifacts.

        An empty selection is represented by an empty JSONL and a header-only
        CSV, but only when the caller supplies the run/config identity.
        """

        canonical = self._validate_records(records)
        identity = self._identity(canonical, run_id, config_version, schema_version)
        ordered = tuple(sorted(canonical, key=self._ordering_key))
        jsonl_bytes = self._jsonl_bytes(ordered)
        csv_bytes = self._csv_bytes(ordered)
        stem = self._filename_stem(identity[0], identity[1])
        jsonl_path = self.workspace / f"{stem}.jsonl"
        csv_path = self.workspace / f"{stem}.csv"

        self.workspace.mkdir(parents=True, exist_ok=True)
        existing = self._existing_result(jsonl_path, csv_path, identity[2], len(ordered))
        if existing is not None:
            if jsonl_path.read_bytes() == jsonl_bytes and csv_path.read_bytes() == csv_bytes:
                verified = self.verify_artifact_pair(
                    jsonl_path, csv_path, expected_records=ordered,
                    expected_run_id=identity[0], expected_config_version=identity[1],
                    expected_schema_version=identity[2],
                )
                return self._result(jsonl_path, csv_path, identity[2], len(ordered), verified)
            raise PipelineArtifactCollisionError(
                f"pipeline artifact identity already exists: '{stem}'"
            )

        jsonl_temp: Path | None = None
        csv_temp: Path | None = None
        published: list[Path] = []
        try:
            jsonl_temp = self._write_temp(".jsonl", jsonl_bytes)
            csv_temp = self._write_temp(".csv", csv_bytes)
            os.replace(jsonl_temp, jsonl_path)
            published.append(jsonl_path)
            os.replace(csv_temp, csv_path)
            published.append(csv_path)
        except Exception:
            for path in published:
                path.unlink(missing_ok=True)
            raise
        finally:
            if jsonl_temp is not None:
                jsonl_temp.unlink(missing_ok=True)
            if csv_temp is not None:
                csv_temp.unlink(missing_ok=True)

        try:
            verified = self.verify_artifact_pair(
                jsonl_path, csv_path, expected_records=ordered,
                expected_run_id=identity[0], expected_config_version=identity[1],
                expected_schema_version=identity[2],
            )
        except Exception:
            jsonl_path.unlink(missing_ok=True)
            csv_path.unlink(missing_ok=True)
            raise
        return self._result(jsonl_path, csv_path, identity[2], len(ordered), verified)

    def read_jsonl(self, path: Path | str) -> tuple[CanonicalAIOutput, ...]:
        """Load an authoritative JSONL artifact through the canonical model."""

        records: list[CanonicalAIOutput] = []
        try:
            with Path(path).open("r", encoding="utf-8", newline="") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    records.append(CanonicalAIOutput.model_validate(json.loads(line)))
        except (OSError, json.JSONDecodeError, ValidationError) as error:
            raise PipelineArtifactError(f"invalid canonical JSONL artifact: {error}") from error
        return tuple(records)

    def artifact_paths(self, run_id: str, config_version: str) -> tuple[Path, Path]:
        """Return the canonical JSONL/CSV paths for a run identity."""
        stem = self._filename_stem(run_id, config_version)
        return self.workspace / f"{stem}.jsonl", self.workspace / f"{stem}.csv"

    def verify_artifact_pair(
        self,
        jsonl_path: Path | str,
        csv_path: Path | str,
        *,
        expected_records: Sequence[CanonicalAIOutput | Mapping[str, Any]] | None = None,
        expected_run_id: str | None = None,
        expected_config_version: str | None = None,
        expected_schema_version: str | None = None,
    ) -> PipelineArtifactVerification:
        """Independently verify both projections and their canonical identity.

        This is intentionally read-only and recomputes hashes from the bytes on
        disk, so evidence collectors cannot vouch for declared values alone.
        """
        json_path, csv_path = Path(jsonl_path), Path(csv_path)
        if not json_path.is_file() or not csv_path.is_file():
            raise PipelineArtifactError("canonical artifact pair is incomplete or missing")
        records = self.read_jsonl(json_path)
        canonical = self._validate_records(records)
        if tuple(sorted(canonical, key=self._ordering_key)) != canonical:
            raise PipelineArtifactError("canonical JSONL ordering is not deterministic")
        if json_path.read_bytes() != self._jsonl_bytes(canonical):
            raise PipelineArtifactError("canonical JSONL byte/semantic round trip failed")
        run_id, config_version, schema_version = self._identity(
            canonical, expected_run_id, expected_config_version, expected_schema_version
        )
        if expected_records is not None:
            expected = tuple(sorted(self._validate_records(expected_records), key=self._ordering_key))
            if tuple(r.model_dump(mode="json") for r in expected) != tuple(
                r.model_dump(mode="json") for r in canonical
            ):
                raise PipelineArtifactError("artifact records do not match expected canonical records")
        if csv_path.read_bytes() != self._csv_bytes(canonical):
            raise PipelineArtifactError("CSV artifact does not match canonical JSONL projection")
        return PipelineArtifactVerification(
            jsonl_path=json_path,
            csv_path=csv_path,
            record_count=len(canonical),
            run_id=run_id,
            config_version=config_version,
            schema_version=schema_version,
            jsonl_sha256=hashlib.sha256(json_path.read_bytes()).hexdigest(),
            csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            round_trip_validated=True,
            csv_projection_validated=True,
            semantic_records_validated=True,
        )

    @staticmethod
    def _validate_records(
        records: Sequence[CanonicalAIOutput | Mapping[str, Any]],
    ) -> tuple[CanonicalAIOutput, ...]:
        canonical: list[CanonicalAIOutput] = []
        for index, record in enumerate(records):
            try:
                if isinstance(record, CanonicalAIOutput):
                    validated = CanonicalAIOutput.model_validate(record.model_dump(mode="json"))
                else:
                    validated = CanonicalAIOutput.model_validate(record)
            except ValidationError as error:
                raise PipelineArtifactError(f"record {index} is not canonical: {error}") from error
            if validated.selection is None or not validated.selection.selected:
                raise PipelineArtifactError("pipeline artifact records must be selected")
            PipelineArtifactWriter._assert_safe_payload(validated.model_dump(mode="json"))
            canonical.append(validated)
        return tuple(canonical)

    @classmethod
    def _assert_safe_payload(cls, value: object, path: tuple[str, ...] = ()) -> None:
        """Reject non-finite values and dense embeddings hidden in free-form metadata.

        Canonical ``EmbeddingRecord`` contains only its URI and descriptive
        fields, so it is preserved.  A numeric sequence in metadata is not a
        canonical embedding representation and is rejected rather than leaked.
        """

        if isinstance(value, Mapping):
            for key, child in value.items():
                key_text = str(key)
                child_path = (*path, key_text)
                normalized = key_text.lower().replace("-", "_").replace(" ", "_")
                if cls._is_numeric_sequence(child) and (
                    normalized in _RAW_VECTOR_KEYS or "metadata" in path
                ):
                    raise PipelineArtifactError(
                        f"raw embedding vector is not allowed at '{'.'.join(child_path)}'"
                    )
                cls._assert_safe_payload(child, child_path)
            return
        if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
            for index, child in enumerate(value):
                cls._assert_safe_payload(child, (*path, str(index)))
            return
        if isinstance(value, Real) and not isinstance(value, bool) and not math.isfinite(float(value)):
            raise PipelineArtifactError(f"non-finite value is not allowed at '{'.'.join(path)}'")

    @staticmethod
    def _is_numeric_sequence(value: object) -> bool:
        if not isinstance(value, Sequence) or isinstance(value, str | bytes | bytearray):
            return False
        return bool(value) and all(
            isinstance(item, Real) and not isinstance(item, bool) for item in value
        )

    @staticmethod
    def _identity(
        records: Sequence[CanonicalAIOutput],
        run_id: str | None,
        config_version: str | None,
        schema_version: str | None,
    ) -> tuple[str, str, str]:
        if records:
            first = records[0].provenance
            expected = (first.run_id, first.config_version, first.schema_version)
            if any(
                (record.provenance.run_id, record.provenance.config_version, record.provenance.schema_version)
                != expected
                for record in records
            ):
                raise PipelineArtifactError("records must share run/config/schema identity")
            if run_id is not None and run_id != expected[0]:
                raise PipelineArtifactError("run_id does not match canonical records")
            if config_version is not None and config_version != expected[1]:
                raise PipelineArtifactError("config_version does not match canonical records")
            if schema_version is not None and schema_version != expected[2]:
                raise PipelineArtifactError("schema_version does not match canonical records")
            return expected
        if not run_id or not config_version or not schema_version:
            raise PipelineArtifactError(
                "empty selected output requires run_id, config_version, and schema_version"
            )
        return run_id, config_version, schema_version

    @staticmethod
    def _ordering_key(record: CanonicalAIOutput) -> tuple[int, int, str, str]:
        selection = record.selection
        rank = selection.rank if selection is not None else None
        return (
            rank is None,
            rank if rank is not None else 2**31 - 1,
            record.frame.dataset_id,
            record.frame.frame_id,
        )

    @staticmethod
    def _jsonl_bytes(records: Sequence[CanonicalAIOutput]) -> bytes:
        lines = [
            json.dumps(
                record.model_dump(mode="json"),
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            for record in records
        ]
        return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")

    @staticmethod
    def _csv_bytes(records: Sequence[CanonicalAIOutput]) -> bytes:
        import io

        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=_CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow(PipelineArtifactWriter._csv_row(record))
        return buffer.getvalue().encode("utf-8")

    @staticmethod
    def _csv_row(record: CanonicalAIOutput) -> dict[str, object]:
        provenance = record.provenance
        selection = record.selection
        return {
            "run_id": provenance.run_id,
            "config_version": provenance.config_version,
            "dataset_id": record.frame.dataset_id,
            "frame_id": record.frame.frame_id,
            "scene": record.frame.scene or "",
            "timestamp": record.frame.timestamp if record.frame.timestamp is not None else "",
            "camera_channel": record.frame.camera_channel or "",
            "processing_status": record.processing.status.value,
            "perception_task": record.perception_output.task_type.value,
            "model_id": provenance.model_id or "",
            "model_family": provenance.model_family or "",
            "model_name": provenance.model_name,
            "model_version": provenance.model_version,
            "checkpoint_ref": provenance.checkpoint_ref or "",
            "config_hash": provenance.config_hash or "",
            "encoder_name": provenance.encoder_name,
            "encoder_version": provenance.encoder_version,
            "uncertainty_method": record.uncertainty_result.method if record.uncertainty_result else "",
            "uncertainty_status": record.uncertainty_result.status.value if record.uncertainty_result else "",
            "uncertainty_raw": record.uncertainty_result.frame_score_raw if record.uncertainty_result else "",
            "uncertainty_normalized": record.uncertainty_result.frame_score_normalized if record.uncertainty_result else "",
            "novelty_raw": record.scores.novelty.raw if record.scores and record.scores.novelty else "",
            "novelty_normalized": record.scores.novelty.normalized if record.scores and record.scores.novelty else "",
            "rarity_raw": record.scores.rarity.raw if record.scores and record.scores.rarity else "",
            "rarity_normalized": record.scores.rarity.normalized if record.scores and record.scores.rarity else "",
            "base_priority_score": record.scores.base_priority_score if record.scores else "",
            "selection_status": selection.status.value if selection else "",
            "selected": str(selection.selected).lower() if selection else "false",
            "rank": selection.rank if selection and selection.rank is not None else "",
            "final_score": selection.final_score if selection and selection.final_score is not None else "",
            "cluster_id": selection.cluster_id if selection and selection.cluster_id is not None else "",
            "reason_codes": json.dumps(
                [code.value for code in selection.reason_codes] if selection else [],
                allow_nan=False,
                separators=(",", ":"),
            ),
            "duplicate_status": selection.duplicate_status if selection and selection.duplicate_status else "",
            "temporal_status": selection.temporal_status if selection and selection.temporal_status else "",
        }

    def _write_temp(self, suffix: str, payload: bytes) -> Path:
        descriptor, raw_path = tempfile.mkstemp(prefix=".pipeline-artifact-", suffix=suffix, dir=self.workspace)
        path = Path(raw_path)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return path

    @staticmethod
    def _filename_stem(run_id: str, config_version: str) -> str:
        safe_run_id = _SAFE_NAME.sub("-", run_id).strip("-")
        safe_config = _SAFE_NAME.sub("-", config_version).strip("-")
        return f"{safe_run_id}--{safe_config}"

    def _existing_result(
        self,
        jsonl_path: Path,
        csv_path: Path,
        schema_version: str,
        record_count: int,
    ) -> PipelineArtifactResult | None:
        jsonl_exists = jsonl_path.exists()
        csv_exists = csv_path.exists()
        if not jsonl_exists and not csv_exists:
            return None
        if not jsonl_exists or not csv_exists:
            raise PipelineArtifactCollisionError("incomplete existing pipeline artifact pair")
        return self._result(jsonl_path, csv_path, schema_version, record_count)

    @staticmethod
    def _result(
        jsonl_path: Path,
        csv_path: Path,
        schema_version: str,
        record_count: int,
        verification: PipelineArtifactVerification | None = None,
    ) -> PipelineArtifactResult:
        return PipelineArtifactResult(
            jsonl_path=jsonl_path,
            csv_path=csv_path,
            schema_version=schema_version,
            record_count=record_count,
            jsonl_sha256=hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
            csv_sha256=hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            round_trip_validated=verification.round_trip_validated if verification else False,
        )

    def _verify_round_trip(
        self,
        jsonl_path: Path,
        source: Sequence[CanonicalAIOutput],
    ) -> None:
        restored = self.read_jsonl(jsonl_path)
        if tuple(record.model_dump(mode="json") for record in restored) != tuple(
            record.model_dump(mode="json") for record in source
        ):
            raise PipelineArtifactError("canonical JSONL semantic round trip failed")

    @staticmethod
    def _verify_csv(csv_path: Path, record_count: int) -> None:
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            header = tuple(reader.fieldnames or ())
        if len(rows) != record_count or header != _CSV_FIELDS:
            raise PipelineArtifactError("derived CSV validation failed")
