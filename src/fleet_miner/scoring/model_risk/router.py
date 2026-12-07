"""Explicit resolution of approved task-specific uncertainty adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from fleet_miner.domain.enums import ModelRiskMethod, PerceptionTask
from fleet_miner.inference.models import (
    DepthCapabilities,
    DetectionCapabilities,
    DetectionSuppressionMode,
    PerceptionCapabilities,
    SegmentationCapabilities,
)
from fleet_miner.scoring.uncertainty import ModelRiskInputError, UncertaintyAdapter


@dataclass(frozen=True, slots=True)
class UncertaintyRouteConfig:
    method: ModelRiskMethod
    config_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.method, ModelRiskMethod):
            raise TypeError("method must be a ModelRiskMethod")
        if not isinstance(self.config_version, str) or not self.config_version.strip():
            raise ValueError("config_version must be a non-empty string")


class UncertaintyRouter:
    """Resolve only a locked route whose task/capabilities are compatible."""

    def __init__(self, *, adapters: Mapping[ModelRiskMethod, UncertaintyAdapter]) -> None:
        self._adapters: dict[ModelRiskMethod, UncertaintyAdapter] = {}
        for method, adapter in adapters.items():
            if not isinstance(method, ModelRiskMethod):
                raise ModelRiskInputError("router keys must be ModelRiskMethod")
            if not isinstance(adapter, UncertaintyAdapter):
                raise ModelRiskInputError("router adapter must implement UncertaintyAdapter")
            if getattr(adapter, "method", None) != method.value:
                raise ModelRiskInputError(
                    f"router adapter method mismatch for '{method.value}'"
                )
            self._adapters[method] = adapter

    def resolve(
        self,
        *,
        task_type: PerceptionTask,
        capabilities: PerceptionCapabilities,
        config: UncertaintyRouteConfig,
    ) -> UncertaintyAdapter:
        if not isinstance(task_type, PerceptionTask):
            raise ModelRiskInputError("task_type must be a PerceptionTask")
        if not isinstance(config, UncertaintyRouteConfig):
            raise ModelRiskInputError("config must be an UncertaintyRouteConfig")
        if capabilities.task_type is not task_type:
            raise ModelRiskInputError("capabilities task does not match requested task")
        self._validate_capabilities(task_type, capabilities, config.method)
        try:
            return self._adapters[config.method]
        except KeyError as exc:
            raise ModelRiskInputError(
                f"uncertainty adapter is not registered for '{config.method.value}'"
            ) from exc

    @staticmethod
    def _validate_capabilities(
        task_type: PerceptionTask,
        capabilities: PerceptionCapabilities,
        method: ModelRiskMethod,
    ) -> None:
        if method is ModelRiskMethod.LIUS:
            if (
                task_type is not PerceptionTask.DETECTION
                or not isinstance(capabilities, DetectionCapabilities)
                or capabilities.suppression_mode is not DetectionSuppressionMode.NMS_BASED
                or not capabilities.pre_nms_output_available
            ):
                raise ModelRiskInputError("LIUS requires NMS-based detection with pre-NMS output")
            return
        if method is ModelRiskMethod.DETECTION_TTA:
            if (
                task_type is not PerceptionTask.DETECTION
                or not isinstance(capabilities, DetectionCapabilities)
                or capabilities.suppression_mode is not DetectionSuppressionMode.NMS_FREE
                or not capabilities.tta_compatible
                or not capabilities.class_probabilities_available
            ):
                raise ModelRiskInputError(
                    "detection TTA requires NMS-free, TTA-compatible detection "
                    "with class probabilities"
                )
            return
        if method is ModelRiskMethod.SEGMENTATION_GMM_ALL:
            if task_type is not PerceptionTask.SEGMENTATION or not isinstance(
                capabilities, SegmentationCapabilities
            ):
                raise ModelRiskInputError("segmentation GMM-All requires segmentation capabilities")
            return
        if method is ModelRiskMethod.DEPTH_TTA:
            if (
                task_type is not PerceptionTask.DEPTH
                or not isinstance(capabilities, DepthCapabilities)
                or not capabilities.tta_compatible
            ):
                raise ModelRiskInputError("depth TTA requires TTA-compatible depth capabilities")
            return
        raise ModelRiskInputError(f"unsupported uncertainty method '{method}'")
