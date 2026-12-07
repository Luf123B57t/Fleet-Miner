"""PAL-compatible pre-NMS evidence and deterministic association helpers."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class PreNMSConfig:
    pre_nms_score_threshold: float = 0.30
    pre_nms_max_boxes: int = 1000
    tau_match: float = 0.50

    def __post_init__(self) -> None:
        if not 0 <= self.pre_nms_score_threshold <= 1:
            raise ValueError("pre_nms_score_threshold must be between zero and one")
        if self.pre_nms_max_boxes <= 0:
            raise ValueError("pre_nms_max_boxes must be positive")
        if not 0 <= self.tau_match <= 1:
            raise ValueError("tau_match must be between zero and one")


def _iou(left: Sequence[float], right: Sequence[float]) -> float:
    lx1, ly1, lx2, ly2 = left
    rx1, ry1, rx2, ry2 = right
    ix1, iy1 = max(lx1, rx1), max(ly1, ry1)
    ix2, iy2 = min(lx2, rx2), min(ly2, ry2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    left_area = max(0.0, lx2 - lx1) * max(0.0, ly2 - ly1)
    right_area = max(0.0, rx2 - rx1) * max(0.0, ry2 - ry1)
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def eligible_proposals(
    proposals: Sequence[tuple[Sequence[float], float]], config: PreNMSConfig
) -> tuple[tuple[float, float, float, float], ...]:
    ranked = [
        (index, tuple(float(value) for value in box), float(score))
        for index, (box, score) in enumerate(proposals)
        if math.isfinite(float(score)) and float(score) >= config.pre_nms_score_threshold
    ]
    ranked.sort(key=lambda item: (-item[2], item[0]))
    return tuple(item[1] for item in ranked[: config.pre_nms_max_boxes])


def associate_pre_nms_counts(
    proposals: Sequence[tuple[Sequence[float], float]],
    final_boxes: Sequence[Sequence[float]],
    config: PreNMSConfig,
) -> tuple[int, ...]:
    eligible = eligible_proposals(proposals, config)
    return tuple(
        sum(_iou(raw_box, final_box) >= config.tau_match for raw_box in eligible)
        for final_box in final_boxes
    )


@dataclass(frozen=True, slots=True)
class PreNMSArtifact:
    schema_version: str
    run_id: str
    dataset_id: str
    frame_id: str
    model_identity_hash: str
    matching_config: Mapping[str, float | int]
    entries: Mapping[str, int]
    raw_proposal_digest: str
    checksum: str

    def payload(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "dataset_id": self.dataset_id,
            "frame_id": self.frame_id,
            "model_identity_hash": self.model_identity_hash,
            "matching_config": dict(self.matching_config),
            "entries": dict(self.entries),
            "raw_proposal_digest": self.raw_proposal_digest,
        }


class PreNMSArtifactStore:
    """Atomic immutable intermediate evidence store, separate from T028."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def write(self, artifact: PreNMSArtifact) -> str:
        payload = json.dumps(artifact.payload(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        checksum = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        if checksum != artifact.checksum:
            raise ValueError("pre-NMS artifact checksum does not match payload")
        path = self._root / artifact.run_id / f"{artifact.frame_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_text(encoding="utf-8") != payload:
            raise ValueError("pre-NMS artifact collision with different immutable content")
        if not path.exists():
            temporary = path.with_suffix(".tmp")
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(path)
        return str(path)

    def read(self, reference: str) -> PreNMSArtifact:
        path = Path(reference)
        payload = json.loads(path.read_text(encoding="utf-8"))
        checksum = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        return PreNMSArtifact(
            schema_version=str(payload["schema_version"]),
            run_id=str(payload["run_id"]),
            dataset_id=str(payload["dataset_id"]),
            frame_id=str(payload["frame_id"]),
            model_identity_hash=str(payload["model_identity_hash"]),
            matching_config=dict(payload["matching_config"]),
            entries={str(key): int(value) for key, value in payload["entries"].items()},
            raw_proposal_digest=str(payload["raw_proposal_digest"]),
            checksum=checksum,
        )


class ArtifactPreNMSProvider:
    """Adapter from immutable intermediate artifacts to the LIUS protocol."""

    def __init__(self, store: PreNMSArtifactStore, references: Mapping[str, str]) -> None:
        self._store = store
        self._references = dict(references)

    def collect(self, frame, prediction):
        from fleet_miner.scoring.model_risk.contracts import PreNMSDetectionBatch, PreNMSInstanceEvidence

        reference = self._references.get(frame.frame_id)
        if reference is None:
            raise ValueError(f"missing pre-NMS artifact for frame '{frame.frame_id}'")
        artifact = self._store.read(reference)
        evidence = tuple(
            PreNMSInstanceEvidence(
                index,
                artifact.entries[prediction_item.prediction_id],
                prediction_item.prediction_id,
            )
            for index, prediction_item in enumerate(prediction.instances)
            if prediction_item.prediction_id is not None
        )
        if len(evidence) != len(prediction.instances):
            raise ValueError("pre-NMS artifact is missing a canonical prediction_id")
        return PreNMSDetectionBatch(frame_id=frame.frame_id, evidence=evidence)
