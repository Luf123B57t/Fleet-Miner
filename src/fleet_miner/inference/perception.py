"""Task-agnostic perception adapter boundary.

Concrete adapters include YOLO/DETR, SegFormer, and Depth Anything.
This module provides their stable registry and contract.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.domain.models import FrameRecord, PredictionOutput
from fleet_miner.inference.models import (
    DepthCapabilities,
    DetectionCapabilities,
    PerceptionCapabilities,
    SegmentationCapabilities,
)


@runtime_checkable
class PerceptionAdapter(Protocol):
    @property
    def task_type(self) -> PerceptionTask:
        ...

    @property
    def model_id(self) -> str:
        ...

    @property
    def model_family(self) -> str:
        ...

    @property
    def model_version(self) -> str:
        ...

    @property
    def checkpoint_ref(self) -> str | None:
        ...

    @property
    def capabilities(self) -> PerceptionCapabilities:
        ...

    def predict(self, frame: FrameRecord) -> PredictionOutput:
        ...


class PerceptionResolutionError(LookupError):
    """Raised when no registered adapter serves a task/model identity."""


class PerceptionAdapterRegistry:
    def __init__(self, adapters: Iterable[PerceptionAdapter] = ()) -> None:
        self._adapters: dict[tuple[PerceptionTask, str], PerceptionAdapter] = {}
        for adapter in adapters:
            self.register(adapter)

    def register(self, adapter: PerceptionAdapter) -> None:
        capabilities = adapter.capabilities
        if not isinstance(
            capabilities,
            (DetectionCapabilities, SegmentationCapabilities, DepthCapabilities),
        ):
            raise TypeError("adapter capabilities must use a typed perception capability contract")
        if capabilities.task_type != adapter.task_type:
            raise ValueError(
                "adapter capability task does not match adapter task: "
                f"{capabilities.task_type}:{adapter.task_type}"
            )
        key = (adapter.task_type, adapter.model_id)
        if key in self._adapters:
            raise ValueError(f"perception adapter already registered: {key[0]}:{key[1]}")
        self._adapters[key] = adapter

    def resolve(self, task_type: PerceptionTask, model_id: str) -> PerceptionAdapter:
        try:
            return self._adapters[(task_type, model_id)]
        except KeyError as exc:
            raise PerceptionResolutionError(f"unknown perception adapter: {task_type}:{model_id}") from exc
