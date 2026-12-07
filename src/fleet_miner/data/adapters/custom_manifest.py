"""Developer-mode CSV, JSON, and JSONL manifest adapter without code execution."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import ValidationError

from fleet_miner.data.adapters.base import DatasetAdapter
from fleet_miner.data.errors import DataSourceError
from fleet_miner.data.models import SourceFrame, SourceItemError
from fleet_miner.domain.models import FrameRecord


class CustomManifestAdapter(DatasetAdapter):
    def __init__(self, profile: Mapping[str, Any], root: Path) -> None:
        self.profile = profile
        self.root = root.resolve()

    def _manifest_path(self) -> Path:
        raw = self.profile["source_options"].get("manifest_uri")
        if not isinstance(raw, str) or not raw:
            raise DataSourceError("Custom profile source_options.manifest_uri must be a non-empty string")
        path = Path(raw)
        candidate = (path if path.is_absolute() else self.root / path).resolve()
        if not candidate.is_relative_to(self.root):
            raise DataSourceError("Custom manifest_uri escapes dataset root")
        if not candidate.exists() or not candidate.is_file():
            raise DataSourceError(f"Custom manifest does not exist: '{candidate}'")
        return candidate

    def _rows(self, path: Path, input_format: str) -> Iterable[tuple[dict[str, Any], str]]:
        if input_format == "csv":
            with path.open("r", encoding="utf-8", newline="") as handle:
                for line_number, row in enumerate(csv.DictReader(handle), start=2):
                    yield dict(row), f"{path.name}:{line_number}"
            return
        if input_format == "json":
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                raise DataSourceError(f"Invalid custom JSON manifest '{path}': {error}") from error
            rows = payload.get("frames") if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                raise DataSourceError("Custom JSON manifest must be an array or an object with a frames array")
            for index, row in enumerate(rows):
                if isinstance(row, dict):
                    yield row, f"{path.name}:item[{index}]"
                else:
                    yield {}, f"{path.name}:item[{index}]"
            return
        if input_format == "jsonl":
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        yield {}, f"{path.name}:{line_number}"
                        continue
                    yield row if isinstance(row, dict) else {}, f"{path.name}:{line_number}"
            return
        raise DataSourceError(f"CustomManifestAdapter does not support input_format '{input_format}'")

    @staticmethod
    def _value(row: Mapping[str, Any], mapped_column: object) -> Any:
        return row.get(mapped_column) if isinstance(mapped_column, str) and mapped_column else None

    @staticmethod
    def _structured_value(value: object) -> object:
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value

    @staticmethod
    def _normalized_relative_uri(value: object) -> str | None:
        if not isinstance(value, str) or not value.strip():
            return None
        return PurePosixPath(value.replace("\\", "/")).as_posix()

    @staticmethod
    def _timestamp(value: object, unit: str) -> int | None:
        if value is None or value == "":
            return None
        if unit == "iso8601":
            if not isinstance(value, str):
                raise ValueError("iso8601 timestamp must be a string")
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                raise ValueError("iso8601 timestamp must include a timezone")
            utc = parsed.astimezone(UTC)
            epoch = datetime(1970, 1, 1, tzinfo=UTC)
            delta = utc - epoch
            result = ((delta.days * 86400 + delta.seconds) * 1_000_000) + delta.microseconds
        else:
            try:
                numeric = Decimal(str(value))
            except (InvalidOperation, ValueError) as error:
                raise ValueError("timestamp must be numeric") from error
            if not numeric.is_finite():
                raise ValueError("timestamp must be finite")
            multiplier = {"us": Decimal(1), "ms": Decimal(1_000), "s": Decimal(1_000_000)}[unit]
            converted = numeric * multiplier
            if converted != converted.to_integral_value():
                raise ValueError("timestamp does not resolve to integer microseconds")
            result = int(converted)
        if result < 0:
            raise ValueError("timestamp must be non-negative")
        return result

    def iter_source_frames(self) -> Iterable[SourceFrame | SourceItemError]:
        options = self.profile["source_options"]
        input_format = options["input_format"]
        mapping = options["mapping"]
        path = self._manifest_path()
        for row, source_ref in self._rows(path, input_format):
            image_uri = self._normalized_relative_uri(self._value(row, mapping.get("image_uri")))
            if image_uri is None:
                yield SourceItemError("MISSING_IMAGE_URI", "mapped image_uri is missing", source_ref, str(mapping.get("image_uri")))
                continue
            native_id = self._value(row, mapping.get("native_id"))
            native_id = str(native_id).strip() if native_id not in (None, "") else image_uri
            try:
                timestamp = self._timestamp(self._value(row, mapping.get("timestamp")), options["timestamp_unit"])
            except ValueError as error:
                yield SourceItemError("INVALID_TIMESTAMP", str(error), source_ref, str(mapping.get("timestamp")), native_id)
                continue
            metadata = {
                column: row[column]
                for column in options.get("metadata_columns", [])
                if isinstance(column, str) and column in row
            }
            annotation_column = mapping.get("annotation_uri")
            annotation_uri = self._normalized_relative_uri(self._value(row, annotation_column))
            candidate_columns = {
                column: self._normalized_relative_uri(row.get(column))
                for column in ("annotation_uri", "label_uri", "ground_truth_uri", "mask_uri", "segmentation_uri", "depth_uri", "depth_map_uri")
                if self._normalized_relative_uri(row.get(column)) is not None
            }
            if annotation_uri is not None and isinstance(annotation_column, str):
                candidate_columns[annotation_column] = annotation_uri
            if "_fleet_miner_annotation" in metadata:
                yield SourceItemError("RESERVED_METADATA_CONFLICT", "manifest metadata cannot overwrite _fleet_miner_annotation", source_ref, "_fleet_miner_annotation", native_id)
                continue
            if annotation_uri is not None:
                metadata["_fleet_miner_annotation"] = {"uri": annotation_uri}
            if candidate_columns:
                metadata["_fleet_miner_annotation_candidates"] = candidate_columns
            declared_capabilities = self.profile.get("task_capabilities")
            task_capabilities = self._structured_value(
                self._value(row, mapping.get("task_capabilities"))
            )
            if task_capabilities is None:
                task_capabilities = declared_capabilities
            ground_truth_refs = self._structured_value(
                self._value(row, mapping.get("ground_truth_refs"))
            )
            try:
                canonical = FrameRecord.model_validate(
                    {
                        "dataset_id": self.profile["dataset_id"],
                        "frame_id": "custom-source-validation",
                        "native_id": native_id,
                        "image_uri": image_uri,
                        "scene": self._value(row, mapping.get("scene")),
                        "timestamp": timestamp,
                        "sample_id": self._value(row, mapping.get("sample_id")),
                        "camera_channel": self._value(row, mapping.get("camera_channel")),
                        "task_capabilities": task_capabilities,
                        "ground_truth_refs": ground_truth_refs,
                        "metadata": metadata,
                    }
                )
            except ValidationError as error:
                yield SourceItemError("INVALID_FRAME_METADATA", str(error), source_ref, native_id=native_id)
                continue
            yield SourceFrame(
                dataset_id=self.profile["dataset_id"],
                native_id=native_id,
                image_uri=image_uri,
                sample_id=canonical.sample_id,
                scene=canonical.scene,
                timestamp=canonical.timestamp,
                camera_channel=canonical.camera_channel,
                task_capabilities=canonical.task_capabilities,
                ground_truth_refs=canonical.ground_truth_refs,
                metadata=metadata,
                source_ref=source_ref,
            )
