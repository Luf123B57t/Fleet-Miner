import pytest

from fleet_miner.domain.enums import DepthType, ModelRiskMethod, PerceptionTask
from fleet_miner.inference.models import (
    DepthCapabilities,
    DetectionCapabilities,
    DetectionSuppressionMode,
    SegmentationCapabilities,
)
from fleet_miner.scoring.model_risk.router import UncertaintyRouteConfig, UncertaintyRouter
from fleet_miner.scoring.uncertainty import ModelRiskInputError


class FakeAdapter:
    def __init__(self, method: str) -> None:
        self.method = method

    def estimate(self, context):
        raise AssertionError("not called by router resolution")


def _router() -> UncertaintyRouter:
    return UncertaintyRouter(
        adapters={
            method: FakeAdapter(method.value)
            for method in ModelRiskMethod
        }
    )


def test_router_resolves_only_capability_compatible_methods() -> None:
    router = _router()
    detection = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_BASED,
        pre_nms_output_available=True,
        class_probabilities_available=False,
        tta_compatible=False,
    )

    adapter = router.resolve(
        task_type=PerceptionTask.DETECTION,
        capabilities=detection,
        config=UncertaintyRouteConfig(ModelRiskMethod.LIUS, "route-v1"),
    )

    assert adapter.method == ModelRiskMethod.LIUS.value


def test_router_rejects_unsupported_route_without_fallback() -> None:
    router = _router()
    yolo_capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_BASED,
        pre_nms_output_available=False,
        class_probabilities_available=False,
        tta_compatible=False,
    )

    with pytest.raises(ModelRiskInputError, match="LIUS"):
        router.resolve(
            task_type=PerceptionTask.DETECTION,
            capabilities=yolo_capabilities,
            config=UncertaintyRouteConfig(ModelRiskMethod.LIUS, "route-v1"),
        )


def test_router_validates_segmentation_and_depth_routes() -> None:
    router = _router()
    segmentation = SegmentationCapabilities(
        pixel_logits_available=True,
        probability_map_available=False,
    )
    depth = DepthCapabilities(
        depth_types=frozenset({DepthType.RELATIVE}),
        valid_mask_available=True,
        tta_compatible=True,
    )

    assert router.resolve(
        task_type=PerceptionTask.SEGMENTATION,
        capabilities=segmentation,
        config=UncertaintyRouteConfig(ModelRiskMethod.SEGMENTATION_GMM_ALL, "route-v1"),
    ).method == ModelRiskMethod.SEGMENTATION_GMM_ALL.value
    assert router.resolve(
        task_type=PerceptionTask.DEPTH,
        capabilities=depth,
        config=UncertaintyRouteConfig(ModelRiskMethod.DEPTH_TTA, "route-v1"),
    ).method == ModelRiskMethod.DEPTH_TTA.value
