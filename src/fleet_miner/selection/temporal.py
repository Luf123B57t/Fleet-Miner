"""Deterministic temporal redundancy and per-scene cap guard."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from numbers import Real

from fleet_miner.domain.models import FrameRecord
from fleet_miner.domain.errors import FleetMinerError

MICROSECONDS_PER_SECOND = 1_000_000


class TemporalGuardError(FleetMinerError):
    """Raised when temporal guard configuration is invalid."""


class TemporalStatus(StrEnum):
    """OpenAPI-aligned temporal decision values."""

    PASSED = "PASSED"
    SUPPRESSED = "SUPPRESSED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True, slots=True)
class TemporalDecision:
    frame_id: str
    status: TemporalStatus
    applicable: bool
    representative_frame_id: str | None = None
    reason: str | None = None


class TemporalGuard:
    """Evaluate temporal constraints against fully accepted representatives."""

    def __init__(
        self,
        *,
        min_gap_seconds: float | None,
        scene_cap: int | None,
    ) -> None:
        if min_gap_seconds is not None:
            if isinstance(min_gap_seconds, bool) or not isinstance(min_gap_seconds, Real):
                raise TemporalGuardError("minimum temporal gap must be numeric")
            if not math.isfinite(float(min_gap_seconds)) or min_gap_seconds < 0:
                raise TemporalGuardError("minimum temporal gap must be finite and non-negative")
        if scene_cap is not None:
            if isinstance(scene_cap, bool) or not isinstance(scene_cap, int) or scene_cap <= 0:
                raise TemporalGuardError("scene cap must be a positive integer")
        self.min_gap_microseconds = _seconds_to_integer_microseconds(min_gap_seconds)
        self.scene_cap = scene_cap

    @property
    def enabled(self) -> bool:
        return self.min_gap_microseconds is not None or self.scene_cap is not None

    def evaluate(
        self,
        frame: FrameRecord,
        representatives: Sequence[FrameRecord],
    ) -> TemporalDecision:
        if not self.enabled:
            return TemporalDecision(
                frame_id=frame.frame_id,
                status=TemporalStatus.UNAVAILABLE,
                applicable=False,
                reason="temporal_guard_disabled",
            )

        applicable = False
        same_scene = tuple(
            representative
            for representative in representatives
            if frame.scene is not None and representative.scene == frame.scene
        )

        if self.min_gap_microseconds is not None and frame.scene is not None and frame.timestamp is not None:
            applicable = True
            comparable = tuple(item for item in same_scene if item.timestamp is not None)
            if comparable:
                representative = min(
                    comparable,
                    key=lambda item: (abs(frame.timestamp - item.timestamp), item.frame_id),
                )
                if abs(frame.timestamp - representative.timestamp) < self.min_gap_microseconds:
                    return TemporalDecision(
                        frame_id=frame.frame_id,
                        status=TemporalStatus.SUPPRESSED,
                        applicable=True,
                        representative_frame_id=representative.frame_id,
                        reason="temporal_gap_below_threshold",
                    )

        if self.scene_cap is not None and frame.scene is not None:
            applicable = True
            if len(same_scene) >= self.scene_cap:
                representative = min(same_scene, key=lambda item: item.frame_id)
                return TemporalDecision(
                    frame_id=frame.frame_id,
                    status=TemporalStatus.SUPPRESSED,
                    applicable=True,
                    representative_frame_id=representative.frame_id,
                    reason="scene_cap_reached",
                )

        if not applicable:
            return TemporalDecision(
                frame_id=frame.frame_id,
                status=TemporalStatus.UNAVAILABLE,
                applicable=False,
                reason="temporal_metadata_unavailable",
            )
        return TemporalDecision(
            frame_id=frame.frame_id,
            status=TemporalStatus.PASSED,
            applicable=True,
        )


def _seconds_to_integer_microseconds(seconds: float | None) -> int | None:
    if seconds is None:
        return None
    try:
        converted = Decimal(str(seconds)) * Decimal(MICROSECONDS_PER_SECOND)
    except (InvalidOperation, ValueError) as exc:
        raise TemporalGuardError("minimum temporal gap must be numeric") from exc
    if not converted.is_finite():
        raise TemporalGuardError("minimum temporal gap must be finite")
    if converted != converted.to_integral_value():
        raise TemporalGuardError("minimum temporal gap must resolve to integer microseconds")
    return int(converted)
