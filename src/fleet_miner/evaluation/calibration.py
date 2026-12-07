"""Deterministic, leakage-safe benchmark calibration split support."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Literal

from fleet_miner.domain.models import FrameRecord


class CalibrationSplitError(ValueError):
    """Raised when eligible benchmark data cannot form two safe splits."""


@dataclass(frozen=True, slots=True)
class CalibrationSplitConfig:
    calibration_fraction: float = 0.20
    seed: int = 0
    strategy: Literal["group_then_frame_hash_v1"] = "group_then_frame_hash_v1"

    def __post_init__(self) -> None:
        if not 0 < self.calibration_fraction < 1:
            raise CalibrationSplitError("calibration_fraction must be between zero and one")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise CalibrationSplitError("seed must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class CalibrationSplit:
    dataset_id: str
    config: CalibrationSplitConfig
    calibration_frame_ids: tuple[str, ...]
    evaluation_frame_ids: tuple[str, ...]
    calibration_group_ids: tuple[str, ...]
    evaluation_group_ids: tuple[str, ...]
    split_hash: str

    @property
    def achieved_calibration_fraction(self) -> float:
        total = len(self.calibration_frame_ids) + len(self.evaluation_frame_ids)
        return len(self.calibration_frame_ids) / total

    def to_manifest(self) -> dict[str, object]:
        """Stable, ID-only metadata sufficient to reproduce this split."""

        return {
            "dataset_id": self.dataset_id,
            "strategy": self.config.strategy,
            "seed": self.config.seed,
            "calibration_fraction": self.config.calibration_fraction,
            "calibration_frame_ids": self.calibration_frame_ids,
            "evaluation_frame_ids": self.evaluation_frame_ids,
            "calibration_group_ids": self.calibration_group_ids,
            "evaluation_group_ids": self.evaluation_group_ids,
            "split_hash": self.split_hash,
            "manifest_version": "fleet-miner-calibration-split/1",
        }


def split_labeled_frames(
    frames: tuple[FrameRecord, ...],
    config: CalibrationSplitConfig = CalibrationSplitConfig(),
) -> CalibrationSplit:
    """Split one labeled dataset by scene/group where canonical metadata permits."""

    if len(frames) < 2:
        raise CalibrationSplitError("at least two eligible labeled frames are required")
    dataset_ids = {frame.dataset_id for frame in frames}
    if len(dataset_ids) != 1:
        raise CalibrationSplitError("calibration frames must belong to one benchmark dataset")
    dataset_id = next(iter(dataset_ids))
    ids = [frame.frame_id for frame in frames]
    if len(ids) != len(set(ids)):
        raise CalibrationSplitError("eligible calibration frame ids must be unique")
    if any(not frame.ground_truth_refs for frame in frames):
        raise CalibrationSplitError("all calibration candidates require ground_truth_refs")

    groups: dict[str, list[str]] = {}
    for frame in frames:
        groups.setdefault(_group_id(frame), []).append(frame.frame_id)
    ordered_groups = sorted(groups, key=lambda group: _rank(dataset_id, group, config.seed))
    target = round(len(frames) * config.calibration_fraction)
    target = min(max(target, 1), len(frames) - 1)
    selected_groups: list[str] = []
    selected_count = 0
    for group in ordered_groups:
        size = len(groups[group])
        if selected_count == 0 or abs((selected_count + size) - target) <= abs(selected_count - target):
            if selected_count + size < len(frames):
                selected_groups.append(group)
                selected_count += size
    if not selected_groups or selected_count == len(frames):
        raise CalibrationSplitError("group-aware split cannot produce non-empty calibration and evaluation partitions")
    calibration_ids = tuple(sorted(frame_id for group in selected_groups for frame_id in groups[group]))
    calibration_set = set(calibration_ids)
    evaluation_ids = tuple(sorted(frame.frame_id for frame in frames if frame.frame_id not in calibration_set))
    split_hash = _split_hash(dataset_id, config, calibration_ids, evaluation_ids)
    return CalibrationSplit(
        dataset_id=dataset_id,
        config=config,
        calibration_frame_ids=calibration_ids,
        evaluation_frame_ids=evaluation_ids,
        calibration_group_ids=tuple(sorted(selected_groups)),
        evaluation_group_ids=tuple(sorted(set(groups) - set(selected_groups))),
        split_hash=split_hash,
    )


def _group_id(frame: FrameRecord) -> str:
    if frame.scene:
        return f"scene:{frame.scene}"
    for key in ("sequence_id", "video_id", "drive_id"):
        value = frame.metadata.get(key)
        if isinstance(value, str) and value.strip():
            return f"{key}:{value}"
    return f"frame:{frame.frame_id}"


def _rank(dataset_id: str, group_id: str, seed: int) -> str:
    return hashlib.sha256(f"fleet-miner/calibration-split/{dataset_id}/{seed}/{group_id}".encode()).hexdigest()


def _split_hash(dataset_id: str, config: CalibrationSplitConfig, calibration: tuple[str, ...], evaluation: tuple[str, ...]) -> str:
    payload = json.dumps({"dataset_id": dataset_id, "config": {"fraction": config.calibration_fraction, "seed": config.seed, "strategy": config.strategy}, "calibration": calibration, "evaluation": evaluation}, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()
