"""Task-aware annotation resolution without persistence or run wiring."""

from fleet_miner.data.annotations.canonical import CANONICAL_GROUND_TRUTH_REFS_V1
from fleet_miner.data.annotations.registry import (
    AnnotationResolverKey,
    AnnotationResolverRegistry,
    build_annotation_resolver_registry,
    register_configured_yolo_detection_resolver,
    register_configured_native_resolvers,
)
from fleet_miner.data.annotations.segmentation_mask import SEGMENTATION_MASK_NPY_V1, SEGMENTATION_MASK_PNG_V1
from fleet_miner.data.annotations.depth_map import DEPTH_NPY_V1, DEPTH_PFM_V1, DEPTH_UINT16_PNG_V1
from fleet_miner.data.annotations.depth_map import DepthMapAnnotationResolver
from fleet_miner.data.annotations.segmentation_mask import SegmentationMaskAnnotationResolver
from fleet_miner.data.annotations.yolo_detection import (
    YoloDetectionAnnotationResolver,
    YoloLabelRoot,
)
from fleet_miner.data.annotations.yolo_txt import (
    YOLO_DETECTION_TXT_V1,
    YoloDetectionRow,
    YoloDetectionSyntaxError,
    parse_yolo_detection_rows,
)

__all__ = [
    "AnnotationResolverKey",
    "AnnotationResolverRegistry",
    "CANONICAL_GROUND_TRUTH_REFS_V1",
    "YOLO_DETECTION_TXT_V1",
    "YoloDetectionRow",
    "YoloDetectionAnnotationResolver",
    "YoloDetectionSyntaxError",
    "YoloLabelRoot",
    "build_annotation_resolver_registry",
    "parse_yolo_detection_rows",
    "register_configured_yolo_detection_resolver",
    "register_configured_native_resolvers",
    "SEGMENTATION_MASK_PNG_V1",
    "SEGMENTATION_MASK_NPY_V1",
    "DEPTH_NPY_V1",
    "DEPTH_UINT16_PNG_V1",
    "DEPTH_PFM_V1",
    "DepthMapAnnotationResolver",
    "SegmentationMaskAnnotationResolver",
]
