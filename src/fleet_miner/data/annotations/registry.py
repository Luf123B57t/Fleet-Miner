"""Exact-match composition for task-aware annotation resolvers."""

from __future__ import annotations

from dataclasses import dataclass

from fleet_miner.application.ports import AnnotationResolverPort
from fleet_miner.data.annotations.canonical import (
    CANONICAL_GROUND_TRUTH_REFS_V1,
    CanonicalReferenceAnnotationResolver,
)
from fleet_miner.data.annotations.yolo_detection import (
    YoloDetectionAnnotationResolver,
    YoloLabelRoot,
)
from fleet_miner.data.annotations.yolo_txt import YOLO_DETECTION_TXT_V1
from fleet_miner.data.annotations.segmentation_mask import (
    SEGMENTATION_MASK_NPY_V1,
    SEGMENTATION_MASK_PNG_V1,
    SegmentationMaskAnnotationResolver,
)
from fleet_miner.data.annotations.depth_map import (
    DEPTH_NPY_V1,
    DEPTH_PFM_V1,
    DEPTH_UINT16_PNG_V1,
    DepthMapAnnotationResolver,
)
from fleet_miner.data.errors import AnnotationResolverNotSupportedError
from fleet_miner.domain.enums import PerceptionTask
from fleet_miner.domain.models import AnnotationResolutionRequest, AnnotationResolutionResult


@dataclass(frozen=True, slots=True)
class AnnotationResolverKey:
    source_type: str
    perception_task: PerceptionTask
    annotation_dialect: str


class AnnotationResolverRegistry:
    """Resolve a concrete annotation resolver by its complete declared identity."""

    def __init__(self) -> None:
        self._resolvers: dict[AnnotationResolverKey, AnnotationResolverPort] = {}

    def register(self, key: AnnotationResolverKey, resolver: AnnotationResolverPort) -> None:
        if key in self._resolvers:
            raise ValueError(f"annotation resolver already registered for {key}")
        self._resolvers[key] = resolver

    def resolve(self, source_type: str, request: AnnotationResolutionRequest) -> AnnotationResolutionResult:
        dialect = request.annotation_dialect
        if dialect is None:
            raise AnnotationResolverNotSupportedError(
                "annotation resolver requires an explicit annotation dialect"
            )
        key = AnnotationResolverKey(source_type, request.perception_task, dialect)
        resolver = self._resolvers.get(key)
        if resolver is None:
            raise AnnotationResolverNotSupportedError(
                "annotation resolver is not registered for "
                f"source_type={source_type!r}, task={request.perception_task.value!r}, dialect={dialect!r}"
            )
        return resolver.resolve(request)


def build_annotation_resolver_registry() -> AnnotationResolverRegistry:
    """Build the limited B1.2a registry from currently evidenced source contracts."""

    registry = AnnotationResolverRegistry()
    for source_type, task in (
        ("canonical_manifest", PerceptionTask.DETECTION),
        ("canonical_manifest", PerceptionTask.SEGMENTATION),
        ("canonical_manifest", PerceptionTask.DEPTH),
        ("custom_manifest", PerceptionTask.DETECTION),
        ("custom_manifest", PerceptionTask.SEGMENTATION),
        ("custom_manifest", PerceptionTask.DEPTH),
        ("kitti_depth", PerceptionTask.DEPTH),
    ):
        registry.register(
            AnnotationResolverKey(source_type, task, CANONICAL_GROUND_TRUTH_REFS_V1),
            CanonicalReferenceAnnotationResolver(),
        )
    return registry


def register_configured_yolo_detection_resolver(
    registry: AnnotationResolverRegistry,
    *,
    image_root_uri: str,
    label_roots: tuple[YoloLabelRoot, ...],
) -> None:
    """Explicitly add one configured Folder/Detection/YOLO TXT resolver."""

    registry.register(
        AnnotationResolverKey("folder", PerceptionTask.DETECTION, YOLO_DETECTION_TXT_V1),
        YoloDetectionAnnotationResolver(image_root_uri, label_roots),
    )


def register_configured_native_resolvers(
    registry: AnnotationResolverRegistry,
    *,
    source_type: str,
    image_root_uri: str | None,
    label_root_uri: str | None,
    annotation_dialect: str,
    depth_type: str | None = None,
    depth_scale: float | None = None,
    invalid_value: float | int | None = None,
    segmentation_ignore_label: int | None = None,
) -> None:
    if annotation_dialect in {SEGMENTATION_MASK_PNG_V1, SEGMENTATION_MASK_NPY_V1}:
        registry.register(
            AnnotationResolverKey(source_type, PerceptionTask.SEGMENTATION, annotation_dialect),
            SegmentationMaskAnnotationResolver(
                source_type=source_type, image_root_uri=image_root_uri, label_root_uri=label_root_uri,
                dialect=annotation_dialect, ignore_label=segmentation_ignore_label,
            ),
        )
    elif annotation_dialect in {DEPTH_NPY_V1, DEPTH_UINT16_PNG_V1, DEPTH_PFM_V1}:
        registry.register(
            AnnotationResolverKey(source_type, PerceptionTask.DEPTH, annotation_dialect),
            DepthMapAnnotationResolver(
                source_type=source_type, image_root_uri=image_root_uri, label_root_uri=label_root_uri,
                dialect=annotation_dialect, depth_type=depth_type, depth_scale=depth_scale,
                invalid_value=invalid_value,
            ),
        )
    else:
        raise ValueError(f"unsupported native annotation dialect {annotation_dialect!r}")
