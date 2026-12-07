"""UncertaintyRouter capability routing contract.

Verifies the "NO SILENT FALLBACK" rule from the dossier: each task-specific
model-risk method (LIUS, DETECTION_TTA, SEGMENTATION_GMM_ALL, DEPTH_TTA) is
only resolved when the perception adapter's declared capabilities are
genuinely compatible — an incompatible request must raise
``ModelRiskInputError`` explicitly, never silently substitute another method.

No model, network, or SQLite is touched — only the real
``fleet_miner.scoring.model_risk.router`` against real capability dataclasses
and a minimal fake ``UncertaintyAdapter``.
"""

from __future__ import annotations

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
    """Minimal stand-in satisfying the ``UncertaintyAdapter`` protocol."""

    def __init__(self, method: ModelRiskMethod) -> None:
        self._method = method.value

    @property
    def method(self) -> str:
        return self._method

    def estimate(self, context):  # pragma: no cover - not exercised by routing tests
        raise NotImplementedError


def _router() -> UncertaintyRouter:
    return UncertaintyRouter(
        adapters={
            ModelRiskMethod.LIUS: FakeAdapter(ModelRiskMethod.LIUS),
            ModelRiskMethod.DETECTION_TTA: FakeAdapter(ModelRiskMethod.DETECTION_TTA),
            ModelRiskMethod.SEGMENTATION_GMM_ALL: FakeAdapter(ModelRiskMethod.SEGMENTATION_GMM_ALL),
            ModelRiskMethod.DEPTH_TTA: FakeAdapter(ModelRiskMethod.DEPTH_TTA),
        }
    )


def _config(method: ModelRiskMethod) -> UncertaintyRouteConfig:
    return UncertaintyRouteConfig(method=method, config_version="s3-router/1.0")


# ---------------------------------------------------------------------------
# LIUS: only NMS-based detection with pre-NMS output available
# ---------------------------------------------------------------------------


def test_lius_resolves_for_nms_based_detection_with_pre_nms_output() -> None:
    router = _router()
    capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_BASED,
        pre_nms_output_available=True,
        class_probabilities_available=False,
        tta_compatible=False,
    )
    adapter = router.resolve(
        task_type=PerceptionTask.DETECTION, capabilities=capabilities, config=_config(ModelRiskMethod.LIUS)
    )
    assert adapter.method == ModelRiskMethod.LIUS.value


def test_lius_rejects_nms_based_detection_without_pre_nms_output() -> None:
    router = _router()
    capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_BASED,
        pre_nms_output_available=False,
        class_probabilities_available=False,
        tta_compatible=False,
    )
    with pytest.raises(ModelRiskInputError):
        router.resolve(
            task_type=PerceptionTask.DETECTION,
            capabilities=capabilities,
            config=_config(ModelRiskMethod.LIUS),
        )


def test_lius_rejects_nms_free_detection() -> None:
    router = _router()
    capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_FREE,
        pre_nms_output_available=False,
        class_probabilities_available=True,
        tta_compatible=True,
    )
    with pytest.raises(ModelRiskInputError):
        router.resolve(
            task_type=PerceptionTask.DETECTION,
            capabilities=capabilities,
            config=_config(ModelRiskMethod.LIUS),
        )


# ---------------------------------------------------------------------------
# DETECTION_TTA: only NMS-free, TTA-compatible, with class probabilities
# ---------------------------------------------------------------------------


def test_detection_tta_resolves_for_nms_free_tta_compatible_detection() -> None:
    router = _router()
    capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_FREE,
        pre_nms_output_available=False,
        class_probabilities_available=True,
        tta_compatible=True,
    )
    adapter = router.resolve(
        task_type=PerceptionTask.DETECTION,
        capabilities=capabilities,
        config=_config(ModelRiskMethod.DETECTION_TTA),
    )
    assert adapter.method == ModelRiskMethod.DETECTION_TTA.value


def test_detection_tta_rejects_when_class_probabilities_unavailable() -> None:
    router = _router()
    capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_FREE,
        pre_nms_output_available=False,
        class_probabilities_available=False,
        tta_compatible=True,
    )
    with pytest.raises(ModelRiskInputError):
        router.resolve(
            task_type=PerceptionTask.DETECTION,
            capabilities=capabilities,
            config=_config(ModelRiskMethod.DETECTION_TTA),
        )


def test_detection_tta_rejects_nms_based_detection() -> None:
    router = _router()
    capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_BASED,
        pre_nms_output_available=True,
        class_probabilities_available=True,
        tta_compatible=True,
    )
    with pytest.raises(ModelRiskInputError):
        router.resolve(
            task_type=PerceptionTask.DETECTION,
            capabilities=capabilities,
            config=_config(ModelRiskMethod.DETECTION_TTA),
        )


# ---------------------------------------------------------------------------
# SEGMENTATION_GMM_ALL: segmentation task only
# ---------------------------------------------------------------------------


def test_segmentation_gmm_all_resolves_for_segmentation_capabilities() -> None:
    router = _router()
    capabilities = SegmentationCapabilities(pixel_logits_available=True, probability_map_available=False)
    adapter = router.resolve(
        task_type=PerceptionTask.SEGMENTATION,
        capabilities=capabilities,
        config=_config(ModelRiskMethod.SEGMENTATION_GMM_ALL),
    )
    assert adapter.method == ModelRiskMethod.SEGMENTATION_GMM_ALL.value


def test_segmentation_gmm_all_rejects_detection_task() -> None:
    router = _router()
    capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_BASED,
        pre_nms_output_available=True,
        class_probabilities_available=False,
        tta_compatible=False,
    )
    with pytest.raises(ModelRiskInputError):
        router.resolve(
            task_type=PerceptionTask.DETECTION,
            capabilities=capabilities,
            config=_config(ModelRiskMethod.SEGMENTATION_GMM_ALL),
        )


# ---------------------------------------------------------------------------
# DEPTH_TTA: only TTA-compatible depth
# ---------------------------------------------------------------------------


def test_depth_tta_resolves_for_tta_compatible_depth() -> None:
    router = _router()
    capabilities = DepthCapabilities(
        depth_types=frozenset({DepthType.RELATIVE}), valid_mask_available=True, tta_compatible=True
    )
    adapter = router.resolve(
        task_type=PerceptionTask.DEPTH, capabilities=capabilities, config=_config(ModelRiskMethod.DEPTH_TTA)
    )
    assert adapter.method == ModelRiskMethod.DEPTH_TTA.value


def test_depth_tta_rejects_non_tta_compatible_depth() -> None:
    router = _router()
    capabilities = DepthCapabilities(
        depth_types=frozenset({DepthType.RELATIVE}), valid_mask_available=True, tta_compatible=False
    )
    with pytest.raises(ModelRiskInputError):
        router.resolve(
            task_type=PerceptionTask.DEPTH, capabilities=capabilities, config=_config(ModelRiskMethod.DEPTH_TTA)
        )


# ---------------------------------------------------------------------------
# Cross-cutting: task/capability mismatch and unregistered method
# ---------------------------------------------------------------------------


def test_resolve_rejects_capabilities_task_mismatch() -> None:
    router = _router()
    segmentation_capabilities = SegmentationCapabilities(
        pixel_logits_available=True, probability_map_available=False
    )
    with pytest.raises(ModelRiskInputError):
        router.resolve(
            task_type=PerceptionTask.DETECTION,
            capabilities=segmentation_capabilities,
            config=_config(ModelRiskMethod.LIUS),
        )


def test_resolve_rejects_unregistered_method() -> None:
    router = UncertaintyRouter(adapters={ModelRiskMethod.LIUS: FakeAdapter(ModelRiskMethod.LIUS)})
    capabilities = DetectionCapabilities(
        suppression_mode=DetectionSuppressionMode.NMS_FREE,
        pre_nms_output_available=False,
        class_probabilities_available=True,
        tta_compatible=True,
    )
    with pytest.raises(ModelRiskInputError):
        router.resolve(
            task_type=PerceptionTask.DETECTION,
            capabilities=capabilities,
            config=_config(ModelRiskMethod.DETECTION_TTA),
        )


def test_router_construction_rejects_adapter_method_mismatch() -> None:
    mismatched = FakeAdapter(ModelRiskMethod.DETECTION_TTA)
    with pytest.raises(ModelRiskInputError):
        UncertaintyRouter(adapters={ModelRiskMethod.LIUS: mismatched})
