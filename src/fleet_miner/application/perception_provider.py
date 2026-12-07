"""Run-scoped production perception adapter resolution."""

from __future__ import annotations

from fleet_miner.application.model_factory import ProductionModelFactoryRegistry
from fleet_miner.application.ports import ModelConfigCommand
from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.inference.detector import YOLO11sAdapter, YOLO11sPerceptionAdapter
from fleet_miner.inference.perception import PerceptionAdapter, PerceptionResolutionError


class ProductionPerceptionProvider:
    """Construct the supported local adapter from the immutable run command."""

    def __init__(self, *, factory_registry: ProductionModelFactoryRegistry | None = None) -> None:
        self._factory_registry = factory_registry

    def resolve(self, model: ModelConfigCommand) -> PerceptionAdapter:
        if self._factory_registry is not None:
            return self._factory_registry.resolve(model)
        if (
            model.perception_task is not PerceptionTask.DETECTION
            or model.model_id != YOLO11sAdapter.detector_id
        ):
            raise PerceptionResolutionError(
                "unsupported production perception adapter: "
                f"{model.perception_task}:{model.model_id}"
            )
        options: dict[str, object] = {
            "model_version": model.model_version,
            "config_hash": model.config_hash,
            "confidence_threshold": model.confidence_threshold,
            "device": self._yolo_device(model.device),
        }
        if model.checkpoint_ref is not None:
            options["checkpoint_ref"] = model.checkpoint_ref
        return YOLO11sPerceptionAdapter(
            legacy_adapter=YOLO11sAdapter(**options),
            assign_prediction_ids_enabled=True,
        )

    @staticmethod
    def _yolo_device(device: str) -> str:
        mapped = {"CPU": "cpu", "CUDA": "cuda", "MPS": "mps"}.get(device)
        if mapped is None:
            raise PerceptionResolutionError(
                f"unsupported YOLO11s device configuration: {device}"
            )
        return mapped
