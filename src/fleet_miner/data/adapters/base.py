"""Shared adapter boundary for source-specific normalization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path

from fleet_miner.data.models import SourceFrame, SourceItemError


class DatasetAdapter(ABC):
    @property
    def artifact_roots(self) -> tuple[Path, ...]:
        """Additional local roots allowed for materialized source images."""

        return ()

    @abstractmethod
    def iter_source_frames(self) -> Iterable[SourceFrame | SourceItemError]:
        """Normalize source records or return structured item-level errors."""
