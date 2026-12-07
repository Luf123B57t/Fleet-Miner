"""Immutable local Known Memory manifest resolution."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata


class KnownMemoryIntegrityError(ValueError):
    """Raised when a run's locked reference manifest is missing or changed."""


@dataclass(frozen=True, slots=True)
class KnownMemoryManifest:
    schema_version: str
    reference_set_id: str
    reference_set_version: str
    manifest_hash: str
    encoder_name: str
    encoder_version: str
    encoder_config_hash: str
    embedding_dimension: int
    dtype: str
    normalization: str
    entries: tuple[EmbeddingResult, ...]


class KnownMemoryProvider:
    def resolve(
        self,
        reference_set_ref: str,
        *,
        expected_hash: str | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> KnownMemoryManifest:
        path = Path(reference_set_ref).expanduser()
        try:
            if not path.is_file():
                raise KnownMemoryIntegrityError(f"Known Memory manifest is not accessible: {reference_set_ref}")
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise KnownMemoryIntegrityError("Known Memory manifest root must be an object")
        except KnownMemoryIntegrityError:
            raise
        except Exception as error:
            raise KnownMemoryIntegrityError("Known Memory manifest is malformed JSON") from error
        declared_hash = raw.get("manifest_hash")
        hash_payload = dict(raw)
        hash_payload.pop("manifest_hash", None)
        try:
            canonical = json.dumps(hash_payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as error:
            raise KnownMemoryIntegrityError("Known Memory manifest contains non-JSON-safe values") from error
        manifest_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if expected_hash is not None and manifest_hash != expected_hash:
            raise KnownMemoryIntegrityError("Known Memory manifest changed after run lock")
        if not isinstance(declared_hash, str) or declared_hash != manifest_hash:
            raise KnownMemoryIntegrityError("Known Memory manifest_hash does not match manifest content")
        required = (
            "schema_version", "reference_set_id", "reference_set_version", "manifest_hash", "encoder_name",
            "encoder_version", "encoder_config_hash", "embedding_dimension", "dtype",
            "normalization", "entries",
        )
        if any(field not in raw for field in required):
            raise KnownMemoryIntegrityError("Known Memory manifest is missing required metadata")
        text_fields = ("schema_version", "reference_set_id", "reference_set_version", "manifest_hash", "encoder_name", "encoder_version", "encoder_config_hash", "dtype", "normalization")
        if any(not isinstance(raw.get(field), str) or not raw[field].strip() for field in text_fields):
            raise KnownMemoryIntegrityError("Known Memory textual metadata must be non-empty")
        dimension_value = raw["embedding_dimension"]
        if isinstance(dimension_value, bool) or not isinstance(dimension_value, int) or dimension_value <= 0:
            raise KnownMemoryIntegrityError("Known Memory embedding_dimension must be a positive integer")
        dimension = dimension_value
        if raw["normalization"] != "l2":
            raise KnownMemoryIntegrityError("Known Memory normalization must be l2")
        if not isinstance(raw.get("entries"), list):
            raise KnownMemoryIntegrityError("Known Memory entries must be a list")
        entries: list[EmbeddingResult] = []
        seen: set[str] = set()
        total_entries = len(raw["entries"])
        for processed_entries, item in enumerate(raw["entries"], start=1):
            if not isinstance(item, dict) or not isinstance(item.get("dataset_id"), str) or not item["dataset_id"].strip() or not isinstance(item.get("frame_id"), str) or not item["frame_id"].strip():
                raise KnownMemoryIntegrityError("Known Memory entry identity is invalid")
            if item["frame_id"] in seen:
                raise KnownMemoryIntegrityError("Known Memory contains duplicate frame_id")
            seen.add(item["frame_id"])
            raw_vector = item.get("vector")
            if not isinstance(raw_vector, list | tuple) or not raw_vector:
                raise KnownMemoryIntegrityError("Known Memory vector must be a non-empty sequence")
            if any(isinstance(value, bool) or not isinstance(value, int | float) for value in raw_vector):
                raise KnownMemoryIntegrityError("Known Memory vector contains a non-numeric value")
            vector = tuple(float(value) for value in raw_vector)
            if len(vector) != dimension or not all(math.isfinite(value) for value in vector):
                raise KnownMemoryIntegrityError("Known Memory vectors must be finite and dimension-consistent")
            norm = math.sqrt(sum(value * value for value in vector))
            if raw["normalization"] == "l2" and not math.isclose(norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
                raise KnownMemoryIntegrityError("Known Memory vector normalization is invalid")
            entries.append(
                EmbeddingResult(
                    dataset_id=item["dataset_id"],
                    frame_id=item["frame_id"],
                    vector=vector,
                    metadata=EncoderMetadata(
                        encoder_name=str(raw["encoder_name"]),
                        encoder_version=str(raw["encoder_version"]),
                        config_hash=str(raw["encoder_config_hash"]),
                        expected_dimension=dimension,
                    ),
                )
            )
            if progress_callback is not None:
                progress_callback(processed_entries, total_entries, item["frame_id"])
        return KnownMemoryManifest(
            schema_version=str(raw["schema_version"]),
            reference_set_id=str(raw["reference_set_id"]),
            reference_set_version=str(raw["reference_set_version"]),
            manifest_hash=manifest_hash,
            encoder_name=str(raw["encoder_name"]),
            encoder_version=str(raw["encoder_version"]),
            encoder_config_hash=str(raw["encoder_config_hash"]),
            embedding_dimension=dimension,
            dtype=str(raw["dtype"]),
            normalization=str(raw["normalization"]),
            entries=tuple(entries),
        )
