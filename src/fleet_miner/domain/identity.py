"""Deterministic identities for persisted inference records."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

from fleet_miner.domain.models import PredictionRecord


def canonical_json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


def assign_prediction_ids(
    *,
    frame_id: str,
    model_identity: str,
    predictions: Sequence[PredictionRecord],
) -> tuple[PredictionRecord, ...]:
    """Assign stable IDs without depending on database insertion order."""

    ordinals: dict[str, int] = {}
    result: list[PredictionRecord] = []
    for prediction in predictions:
        payload = prediction.model_dump(mode="json", exclude={"prediction_id"})
        serialized = canonical_json(payload)
        ordinal = ordinals.get(serialized, 0)
        ordinals[serialized] = ordinal + 1
        material = canonical_json(
            {
                "schema": "fleet-miner/prediction-id/v1",
                "frame_id": frame_id,
                "model_identity": model_identity,
                "prediction": payload,
                "duplicate_ordinal": ordinal,
            }
        ).encode("utf-8")
        prediction_id = f"pred-{hashlib.sha256(material).hexdigest()}"
        result.append(prediction.model_copy(update={"prediction_id": prediction_id}))
    return tuple(result)
