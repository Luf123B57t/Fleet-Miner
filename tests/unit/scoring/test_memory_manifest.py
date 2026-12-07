from __future__ import annotations

import hashlib
import json

import pytest

from fleet_miner.scoring.memory_manifest import KnownMemoryIntegrityError, KnownMemoryProvider


def _manifest() -> dict[str, object]:
    value = {
        "schema_version": "known-memory/1",
        "reference_set_id": "known",
        "reference_set_version": "v1",
        "encoder_name": "enc",
        "encoder_version": "1",
        "encoder_config_hash": "hash",
        "embedding_dimension": 2,
        "dtype": "float32",
        "normalization": "l2",
        "entries": [{"dataset_id": "known", "frame_id": "f", "vector": [1.0, 0.0]}],
    }
    value["manifest_hash"] = hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return value


def test_known_memory_manifest_resolves_and_rejects_changed_content(tmp_path) -> None:
    path = tmp_path / "known.json"
    path.write_text(json.dumps(_manifest()), encoding="utf-8")
    provider = KnownMemoryProvider()
    resolved = provider.resolve(str(path))
    assert resolved.manifest_hash
    path.write_text(json.dumps({**_manifest(), "reference_set_version": "v2"}), encoding="utf-8")
    with pytest.raises(KnownMemoryIntegrityError):
        provider.resolve(str(path), expected_hash=resolved.manifest_hash)


def test_known_memory_manifest_reports_each_validated_entry(tmp_path) -> None:
    payload = _manifest()
    payload["entries"] = [
        {"dataset_id": "known", "frame_id": "f-1", "vector": [1.0, 0.0]},
        {"dataset_id": "known", "frame_id": "f-2", "vector": [0.0, 1.0]},
    ]
    unsigned = dict(payload)
    unsigned.pop("manifest_hash")
    payload["manifest_hash"] = hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    path = tmp_path / "known.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    progress = []

    KnownMemoryProvider().resolve(str(path), progress_callback=lambda processed, total, frame_id: progress.append((processed, total, frame_id)))

    assert progress == [(1, 2, "f-1"), (2, 2, "f-2")]


@pytest.mark.parametrize("vector", ([True, 0.0], [False, 1.0], ["1.0", 0.0], [float("nan"), 0.0], [float("inf"), 0.0]))
def test_known_memory_rejects_nonfinite_or_non_numeric_vector_values(tmp_path, vector) -> None:
    payload = _manifest()
    payload["entries"] = [{"dataset_id": "known", "frame_id": "f", "vector": vector}]
    unsigned = dict(payload)
    unsigned.pop("manifest_hash")
    payload["manifest_hash"] = hashlib.sha256(json.dumps(unsigned, allow_nan=True, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    path = tmp_path / "known.json"
    path.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
    with pytest.raises(KnownMemoryIntegrityError):
        KnownMemoryProvider().resolve(str(path))
