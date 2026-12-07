from __future__ import annotations

import pytest

from fleet_miner.application.production_profiles import (
    get_model_version_profile,
    get_production_profile,
    list_model_catalog,
    model_families_for_task,
)
from fleet_miner.domain.enums import PerceptionTask


def test_catalog_exposes_product_task_family_version_hierarchy() -> None:
    catalog = list_model_catalog()

    assert [item.task for item in catalog] == [
        PerceptionTask.DETECTION,
        PerceptionTask.SEGMENTATION,
        PerceptionTask.DEPTH,
    ]
    assert [item.family for item in model_families_for_task(PerceptionTask.DETECTION)] == ["YOLO", "DETR"]
    yolo = model_families_for_task(PerceptionTask.DETECTION)[0]
    by_label = {item.label: item for item in yolo.versions}
    for label in ("YOLOv5n", "YOLOv8s", "YOLOv10m", "YOLO11x", "YOLO26n", "YOLO-NAS-S", "YOLOX-Tiny", "YOLOv8s-worldv2", "YOLO-Pose", "YOLOv8-obb"):
        assert label in by_label
    assert by_label["YOLO11s"].available is True
    assert by_label["YOLOv10m"].available is True
    assert by_label["YOLO-Pose"].unavailable_reason == "pose_task_not_in_current_fleet_miner_contract"


def test_new_yolo_detection_profiles_are_selectable_with_their_exact_risk_routes() -> None:
    profiles = {
        profile.model_id: profile
        for profile in model_families_for_task(PerceptionTask.DETECTION)[0].versions
        if profile.model_id
    }
    for model_id in ("yolov5n", "yolov5s", "yolov5m", "yolov5l", "yolov5x", "yolov9t", "yolov9s", "yolov9m", "yolov9c", "yolov9e"):
        profile = profiles[model_id]
        assert profile.available and profile.uncertainty_method == "lius"
        assert dict(profile.declared_capabilities)["suppression_mode"] == "NMS_BASED"
    for model_id in ("yolov10n", "yolov10s", "yolov10m", "yolov10b", "yolov10l", "yolov10x", "yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x"):
        profile = profiles[model_id]
        assert profile.available and profile.uncertainty_method == "tta_detection_disagreement"
        assert dict(profile.declared_capabilities) == {
            "suppression_mode": "NMS_FREE",
            "pre_nms_output_available": False,
            "class_probabilities_available": True,
            "tta_compatible": True,
        }


def test_supported_profiles_preserve_existing_runtime_routes() -> None:
    cases = (
        (PerceptionTask.DETECTION, "YOLO", "yolo11s", "yolo11s", "lius"),
        (PerceptionTask.DETECTION, "DETR", "detr", "detr-resnet-50", "tta_detection_disagreement"),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b0-ade512", "segformer-b0-ade512", "pixel_entropy_gmm_all"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-small", "depth-anything-v2-small", "tta_relative_disagreement"),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b1-ade512", "segformer-b1-ade512", "pixel_entropy_gmm_all"),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b2-ade512", "segformer-b2-ade512", "pixel_entropy_gmm_all"),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b3-ade512", "segformer-b3-ade512", "pixel_entropy_gmm_all"),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b4-ade512", "segformer-b4-ade512", "pixel_entropy_gmm_all"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-base", "depth-anything-v2-base", "tta_relative_disagreement"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-large", "depth-anything-v2-large", "tta_relative_disagreement"),
    )

    for task, family, version, model_id, method in cases:
        profile = get_production_profile(task, family, version)
        assert (profile.model_id, profile.uncertainty_method) == (model_id, method)
        assert profile.architecture
        assert profile.variant
        assert profile.checkpoint_kind
        assert profile.checkpoint_help
        assert profile.declared_capabilities


def test_segformer_and_depth_catalogs_advertise_exact_dual_layout_support() -> None:
    segformer = get_production_profile(PerceptionTask.SEGMENTATION, "SegFormer", "b0-ade512")
    depth = get_production_profile(PerceptionTask.DEPTH, "Depth Anything", "v2-small")

    assert segformer.accepted_checkpoint_layouts == ("transformers_directory", "hf_state_dict_pth")
    assert depth.accepted_checkpoint_layouts == ("transformers_directory", "hf_state_dict_pth")
    assert "B1/B2/B3/B4/B5" in (segformer.checkpoint_help or "")
    assert "V2 Base" in (depth.checkpoint_help or "")


@pytest.mark.parametrize(
    ("version", "model_id"),
    (("v3-resnet50", "deeplabv3-resnet50"), ("v3-resnet101", "deeplabv3-resnet101"), ("v3-mobilenet-v3-large", "deeplabv3-mobilenet-v3-large")),
)
def test_torchvision_deeplabv3_profiles_are_explicitly_runnable(version: str, model_id: str) -> None:
    profile = get_production_profile(PerceptionTask.SEGMENTATION, "DeepLab", version)
    assert (profile.model_id, profile.runtime_backend, profile.accepted_checkpoint_layouts, profile.uncertainty_method) == (
        model_id, "torchvision_deeplab", ("torchvision_state_dict_pth",), "pixel_entropy_gmm_all",
    )


def test_existing_profiles_match_the_pre_integration_packaging_contract() -> None:
    expected = {
        (PerceptionTask.DETECTION, "YOLO", "yolo11s"): ("yolo11s", "YOLO11", "s", ("yolo_pt",), "lius", True, "ultralytics_yolo", (("suppression_mode", "NMS_BASED"), ("pre_nms_output_available", True), ("class_probabilities_available", False), ("tta_compatible", False))),
        (PerceptionTask.DETECTION, "DETR", "detr"): ("detr-resnet-50", "DETR", "ResNet-50", ("transformers_directory",), "tta_detection_disagreement", False, "transformers_detr", (("suppression_mode", "NMS_FREE"), ("pre_nms_output_available", False), ("class_probabilities_available", True), ("tta_compatible", True))),
        (PerceptionTask.SEGMENTATION, "SegFormer", "b0-ade512"): ("segformer-b0-ade512", "SegFormer", "B0 / ADE512", ("transformers_directory", "hf_state_dict_pth"), "pixel_entropy_gmm_all", True, "transformers_segformer", (("pixel_logits_available", True), ("probability_map_available", True))),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-small"): ("depth-anything-v2-small", "Depth Anything V2", "Small Relative", ("transformers_directory", "hf_state_dict_pth"), "tta_relative_disagreement", True, "transformers_depth", (("depth_types", ("RELATIVE",)), ("valid_mask_available", True), ("tta_compatible", True))),
    }
    for (task, family, version), snapshot in expected.items():
        profile = get_production_profile(task, family, version)
        assert (
            profile.model_id, profile.architecture, profile.variant, profile.accepted_checkpoint_layouts,
            profile.uncertainty_method, profile.calibration_required, profile.runtime_backend,
            profile.declared_capabilities,
        ) == snapshot
    assert get_production_profile(PerceptionTask.DEPTH, "Depth Anything", "v2-small").semantic_config == (
        ("model_type", "depth_anything"),
    )


def test_known_unavailable_and_unknown_versions_are_distinct() -> None:
    assert get_model_version_profile(PerceptionTask.DETECTION, "DETR", "rt-detr").model_id is None
    with pytest.raises(ValueError, match="RT-DETR.*DETR"):
        get_production_profile(PerceptionTask.DETECTION, "DETR", "rt-detr")
    with pytest.raises(ValueError, match="unknown model version"):
        get_production_profile(PerceptionTask.DETECTION, "YOLO", "v999")


@pytest.mark.parametrize(
    ("task", "family", "version", "model_id"),
    (
        (PerceptionTask.SEGMENTATION, "DeepLab", "v3plus-resnet50", "deeplabv3plus-resnet50"),
        (PerceptionTask.SEGMENTATION, "Mask2Former", "swin-s-ade20k", "mask2former-swin-s-ade20k"),
        (PerceptionTask.SEGMENTATION, "Mask2Former", "swin-b-ade20k", "mask2former-swin-b-ade20k"),
        (PerceptionTask.SEGMENTATION, "Mask2Former", "swin-l-ade20k", "mask2former-swin-l-ade20k"),
        (PerceptionTask.SEGMENTATION, "Mask2Former", "swin-t-cityscapes", "mask2former-swin-t-cityscapes"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-metric-small-indoor", "depth-anything-v2-metric-small-indoor"),
        (PerceptionTask.DEPTH, "Depth Anything", "v2-metric-small-outdoor", "depth-anything-v2-metric-small-outdoor"),
    ),
)
def test_unapproved_profiles_remain_catalogued_but_unavailable(task, family, version, model_id) -> None:
    profile = get_model_version_profile(task, family, version)

    assert profile.model_id == model_id
    assert profile.available is False
    assert profile.unavailable_reason
    with pytest.raises(ValueError, match="not supported"):
        get_production_profile(task, family, version)


def test_legacy_yolo11s_version_resolves_without_being_rendered_in_catalog() -> None:
    legacy = get_production_profile(PerceptionTask.DETECTION, "YOLO", "v11")
    assert legacy.model_id == "yolo11s"
    assert all(profile.version != "v11" for profile in model_families_for_task(PerceptionTask.DETECTION)[0].versions)
