"""Observer-only progress events for deterministic selection algorithms."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SelectionProgressEvent:
    phase: str
    completed_units: int | None = None
    total_units: int | None = None
    accepted_count: int | None = None
    target_count: int | None = None
    current_frame_id: str | None = None


SelectionProgressCallback = Callable[[SelectionProgressEvent], None]
