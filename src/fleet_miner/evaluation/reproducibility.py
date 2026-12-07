"""Shared stable identities for evaluation and benchmark metadata."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any


def canonical_payload(value: Any) -> Any:
    """Convert supported config values into deterministic JSON data."""

    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return canonical_payload(asdict(value))
    if isinstance(value, dict):
        return {str(key): canonical_payload(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [canonical_payload(item) for item in value]
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        canonical_payload(value),
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def evaluation_config_hash(
    *,
    task: str,
    dataset_id: str,
    split_identity: str | None,
    top_k: int,
    seed: int,
    candidate_multiplier: float,
    strategy: str,
    model_id: str,
    model_family: str,
    model_version: str,
    checkpoint_ref: str | None,
    model_config: Any,
    uncertainty_method: str,
    uncertainty_config: Any,
    uncertainty_config_version: str | None,
    encoder_name: str,
    encoder_version: str,
    constraints: Any,
) -> str:
    """Hash only reproducibility inputs; exclude time, output and hardware."""

    return canonical_sha256(
        {
            "task": task,
            "dataset_id": dataset_id,
            "split_identity": split_identity,
            "top_k": top_k,
            "seed": seed,
            "candidate_multiplier": candidate_multiplier,
            "strategy": strategy,
            "model": {
                "model_id": model_id,
                "model_family": model_family,
                "model_version": model_version,
                "checkpoint_ref": checkpoint_ref,
                "config": model_config,
            },
            "uncertainty": {
                "method": uncertainty_method,
                "config": uncertainty_config,
                "config_version": uncertainty_config_version,
            },
            "encoder": {
                "name": encoder_name,
                "version": encoder_version,
            },
            "constraints": constraints,
        }
    )
