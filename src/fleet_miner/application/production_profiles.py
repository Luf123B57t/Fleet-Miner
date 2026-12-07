"""Single authority for the product model catalog and runnable production routes."""

from __future__ import annotations

from dataclasses import dataclass

from fleet_miner.domain.enums import PerceptionTask


@dataclass(frozen=True, slots=True)
class ProductionProfile:
    """One user-selectable model version and its optional runtime route."""

    task: PerceptionTask
    model_family: str
    version: str
    label: str
    available: bool
    model_id: str | None
    uncertainty_method: str | None
    checkpoint_layout: str | None
    calibration_required: bool | None
    unavailable_reason: str | None = None
    architecture: str | None = None
    variant: str | None = None
    aliases: tuple[str, ...] = ()
    checkpoint_kind: str | None = None
    checkpoint_hint: str | None = None
    checkpoint_help: str | None = None
    accepted_checkpoint_layouts: tuple[str, ...] = ()
    declared_capabilities: tuple[tuple[str, object], ...] = ()
    semantic_config: tuple[tuple[str, object], ...] = ()
    runtime_backend: str | None = None
    task_semantics: str | None = None
    expected_task: str | None = None
    expected_architecture_tokens: tuple[str, ...] = ()
    expected_scale: str | None = None


@dataclass(frozen=True, slots=True)
class ModelFamilyCatalog:
    family: str
    label: str
    versions: tuple[ProductionProfile, ...]

    @property
    def available(self) -> bool:
        return any(version.available for version in self.versions)


@dataclass(frozen=True, slots=True)
class ModelTaskCatalog:
    task: PerceptionTask
    label: str
    families: tuple[ModelFamilyCatalog, ...]


def _yolo_profile(
    *,
    architecture: str,
    version: str,
    label: str,
    variant: str,
    model_id: str | None = None,
    available: bool = False,
    unavailable_reason: str | None = None,
    runtime_backend: str = "unsupported",
    task_semantics: str = "axis_aligned_detection",
    expected_architecture_tokens: tuple[str, ...] = (),
    expected_scale: str | None = None,
    aliases: tuple[str, ...] = (),
    uncertainty_method: str | None = None,
    suppression_mode: str | None = None,
    pre_nms_output_available: bool = False,
    class_probabilities_available: bool = False,
    tta_compatible: bool = False,
    checkpoint_name: str | None = None,
) -> ProductionProfile:
    """Create an exact YOLO catalog entry without inventing a runtime route."""

    runnable = available and runtime_backend == "ultralytics_yolo"
    if runnable and (uncertainty_method is None or suppression_mode is None):
        raise ValueError("runnable YOLO profiles require an explicit risk route")
    return ProductionProfile(
        task=PerceptionTask.DETECTION,
        model_family="YOLO",
        version=version,
        label=label,
        available=available,
        model_id=model_id,
        uncertainty_method=uncertainty_method if runnable else None,
        checkpoint_layout="file" if runnable else None,
        calibration_required=uncertainty_method == "lius" if runnable else None,
        unavailable_reason=unavailable_reason,
        architecture=architecture,
        variant=variant,
        aliases=aliases,
        checkpoint_kind="yolo_pt" if runnable else None,
        checkpoint_hint=(f"Local Ultralytics checkpoint (typically {checkpoint_name})." if checkpoint_name else f"Local {label} .pt checkpoint") if runnable else None,
        checkpoint_help=(
            f"Checkpoint .pt local đúng {label}{f' (typically {checkpoint_name})' if checkpoint_name else ''}. Backend xác thực architecture + scale từ metadata."
            if runnable
            else None
        ),
        accepted_checkpoint_layouts=("yolo_pt",) if runnable else (),
        declared_capabilities=(
            ("suppression_mode", suppression_mode),
            ("pre_nms_output_available", pre_nms_output_available),
            ("class_probabilities_available", class_probabilities_available),
            ("tta_compatible", tta_compatible),
        )
        if runnable
        else (),
        runtime_backend=runtime_backend,
        task_semantics=task_semantics,
        expected_task="detect" if runnable else None,
        expected_architecture_tokens=expected_architecture_tokens,
        expected_scale=expected_scale,
    )


def _scaled_yolo_profiles(
    *, architecture: str,
    prefix: str,
    sizes: tuple[str, ...],
    supported: bool = False,
    aliases_prefix: str | None = None,
    uncertainty_method: str = "lius",
) -> tuple[ProductionProfile, ...]:
    return tuple(
        _yolo_profile(
            architecture=architecture,
            version=f"{prefix}{size}",
            label=f"{architecture}{size}",
            variant=size,
            model_id=f"{prefix}{size}" if supported else None,
            available=supported,
            unavailable_reason=None if supported else "runtime_profile_not_proven",
            runtime_backend="ultralytics_yolo" if supported else "unsupported",
            expected_architecture_tokens=(architecture.lower().replace("v", "v"),),
            expected_scale=size if supported else None,
            aliases=(
                f"{aliases_prefix or architecture}{size}",
                *(() if architecture != "YOLOv5" else (f"YOLOv5{size}u",)),
            ),
            uncertainty_method=uncertainty_method if supported else None,
            suppression_mode="NMS_BASED" if supported else None,
            pre_nms_output_available=supported,
            checkpoint_name=f"yolov5{size}u.pt" if architecture == "YOLOv5" and supported else None,
        )
        for size in sizes
    )


def _nms_free_yolo_profiles(
    *, architecture: str, prefix: str, sizes: tuple[str, ...]
) -> tuple[ProductionProfile, ...]:
    return tuple(
        _yolo_profile(
            architecture=architecture,
            version=(f"{architecture[4:]}{size}" if architecture.startswith("YOLOv") else f"v{architecture[4:]}{size}"),
            label=f"{architecture}{size}",
            variant=size,
            model_id=f"{prefix}{size}",
            available=True,
            runtime_backend="ultralytics_yolo",
            task_semantics="nms_free_detection",
            expected_architecture_tokens=(architecture.lower(),),
            expected_scale=size,
            aliases=(f"{architecture}{size}",),
            uncertainty_method="tta_detection_disagreement",
            suppression_mode="NMS_FREE",
            class_probabilities_available=True,
            tta_compatible=True,
            checkpoint_name=f"{prefix}{size}.pt",
        )
        for size in sizes
    )


_YOLO_PROFILES: tuple[ProductionProfile, ...] = (
    *_scaled_yolo_profiles(architecture="YOLOv5", prefix="yolov5", sizes=("n", "s", "m", "l", "x"), supported=True),
    *_scaled_yolo_profiles(architecture="YOLOv6", prefix="yolov6", sizes=("n", "t", "s", "m", "l")),
    *(
        _yolo_profile(
            architecture="YOLOv7",
            version=f"v7-{variant.lower()}",
            label=f"YOLOv7{suffix}",
            variant=variant,
            unavailable_reason="native_yolov7_runtime_not_proven",
            runtime_backend="unsupported",
            aliases=(f"YOLOv7{suffix}",),
        )
        for variant, suffix in (("tiny", "-tiny"), ("base", ""), ("x", "-X"), ("w6", "-W6"), ("e6", "-E6"), ("d6", "-D6"), ("e6e", "-E6E"))
    ),
    *_scaled_yolo_profiles(architecture="YOLOv8", prefix="yolov8", sizes=("n", "s", "m", "l", "x"), supported=True),
    *_scaled_yolo_profiles(architecture="YOLOv9", prefix="yolov9", sizes=("t", "s", "m", "c", "e"), supported=True),
    *_nms_free_yolo_profiles(architecture="YOLOv10", prefix="yolov10", sizes=("n", "s", "m", "b", "l", "x")),
    _yolo_profile(
        architecture="YOLOv13",
        version="v13",
        label="YOLOv13",
        variant="external",
        unavailable_reason="runtime_profile_not_proven",
    ),
    *_scaled_yolo_profiles(architecture="YOLO11", prefix="yolo11", sizes=("n", "s", "m", "l", "x"), supported=True, aliases_prefix="YOLOv11"),
    *_nms_free_yolo_profiles(architecture="YOLO26", prefix="yolo26", sizes=("n", "s", "m", "l", "x")),
    *(
        _yolo_profile(
            architecture="YOLO-NAS", version=f"nas-{size.lower()}", label=f"YOLO-NAS-{size}", variant=size,
            unavailable_reason="optional_runtime_dependency_not_installed", runtime_backend="unsupported",
            aliases=(f"YOLO NAS {size}",),
        )
        for size in ("S", "M", "L")
    ),
    *(
        _yolo_profile(
            architecture="YOLOX", version=f"yolox-{size.lower()}", label=f"YOLOX-{label}", variant=label,
            unavailable_reason="native_yolox_runtime_not_proven", runtime_backend="unsupported",
            aliases=(f"YOLOX {label}",),
        )
        for size, label in (("nano", "Nano"), ("tiny", "Tiny"), ("s", "S"), ("m", "M"), ("l", "L"), ("x", "X"))
    ),
    *(
        _yolo_profile(
            architecture="YOLO-World", version=f"world-{size}{suffix}", label=f"YOLOv8{size}-world{suffix}",
            variant=f"{size}-world{suffix}", unavailable_reason="requires_open_vocabulary_class_prompt_contract",
            task_semantics="open_vocab_detection", aliases=(f"world{suffix}", f"YOLOv8{size}-world{suffix}"),
        )
        for size in ("s", "m", "l", "x") for suffix in ("", "v2")
    ),
    *(
        _yolo_profile(
            architecture="YOLO-SEG", version=f"seg-{generation}", label=f"YOLO{generation}-seg", variant=f"{generation}-seg",
            unavailable_reason="instance_segmentation_contract_not_supported", task_semantics="instance_segmentation",
        )
        for generation in ("v8", "11", "26")
    ),
    _yolo_profile(architecture="YOLO-Pose", version="pose", label="YOLO-Pose", variant="pose", unavailable_reason="pose_task_not_in_current_fleet_miner_contract", task_semantics="pose"),
    _yolo_profile(architecture="YOLO-Face", version="face", label="YOLO-Face", variant="face", unavailable_reason="unproven_face_runtime_profile", task_semantics="face_detection"),
    *(
        _yolo_profile(
            architecture="YOLO-OBB", version=f"obb-{generation}", label=f"YOLO{generation}-obb", variant=f"{generation}-obb",
            unavailable_reason="oriented_box_contract_not_supported", task_semantics="oriented_detection",
        )
        for generation in ("v8", "11", "26")
    ),
    _yolo_profile(architecture="YOLOv8-RT / YOLOv8-Lite", version="v8-rt-lite", label="YOLOv8-RT / YOLOv8-Lite", variant="external", unavailable_reason="external_runtime_identity_not_standardized"),
)


def _segformer_profile(
    *, version: str, model_id: str, variant: str, signature: tuple[tuple[str, object], ...]
) -> ProductionProfile:
    return ProductionProfile(
        PerceptionTask.SEGMENTATION, "SegFormer", version, variant, True, model_id,
        "pixel_entropy_gmm_all", "transformers_directory", True,
        architecture="SegFormer", variant=variant,
        aliases=(model_id.replace("-", "_"),), checkpoint_kind="transformers_directory",
        checkpoint_hint=f"Local Transformers {variant} directory",
        checkpoint_help=f"Local Transformers directory verified as exact SegFormer {variant}.",
        accepted_checkpoint_layouts=("transformers_directory",),
        declared_capabilities=(("pixel_logits_available", True), ("probability_map_available", True)),
        semantic_config=(("model_type", "segformer"), *signature),
        runtime_backend="transformers_segformer", task_semantics="semantic_segmentation",
    )


def _relative_depth_profile(
    *, version: str, model_id: str, variant: str, hidden_size: int,
    neck_hidden_sizes: tuple[int, int, int, int], reassemble_hidden_size: int,
) -> ProductionProfile:
    return ProductionProfile(
        PerceptionTask.DEPTH, "Depth Anything", version, variant, True, model_id,
        "tta_relative_disagreement", "transformers_directory", True,
        architecture="Depth Anything V2", variant=f"{variant} Relative",
        aliases=(model_id.replace("-", "_"),), checkpoint_kind="transformers_directory",
        checkpoint_hint=f"Local Transformers Depth Anything V2 {variant} directory",
        checkpoint_help=f"Local Transformers directory verified as exact Depth Anything V2 {variant} relative-depth model.",
        accepted_checkpoint_layouts=("transformers_directory",),
        declared_capabilities=(("depth_types", ("RELATIVE",)), ("valid_mask_available", True), ("tta_compatible", True)),
        semantic_config=(
            ("model_type", "depth_anything"),
            ("backbone_config.hidden_size", hidden_size),
            ("neck_hidden_sizes", neck_hidden_sizes),
            ("reassemble_hidden_size", reassemble_hidden_size),
        ),
        runtime_backend="transformers_depth", task_semantics="depth",
    )


def _deeplabv3_profile(*, version: str, model_id: str, variant: str) -> ProductionProfile:
    return ProductionProfile(
        PerceptionTask.SEGMENTATION, "DeepLab", version, f"DeepLabV3 / {variant}", True, model_id,
        "pixel_entropy_gmm_all", "torchvision_state_dict_pth", True,
        architecture="DeepLabV3", variant=variant, aliases=(model_id.replace("-", "_"),),
        checkpoint_kind="torchvision_state_dict_pth",
        checkpoint_hint=f"Local torchvision DeepLabV3 {variant} state_dict (.pth)",
        checkpoint_help=f"Local state_dict verified as exact torchvision DeepLabV3 {variant}.",
        accepted_checkpoint_layouts=("torchvision_state_dict_pth",),
        declared_capabilities=(("pixel_logits_available", True), ("probability_map_available", True)),
        runtime_backend="torchvision_deeplab", task_semantics="semantic_segmentation",
    )


def _unavailable_profile(
    *, task: PerceptionTask, family: str, version: str, label: str, model_id: str,
    architecture: str, variant: str, reason: str, capabilities: tuple[tuple[str, object], ...] = (),
) -> ProductionProfile:
    return ProductionProfile(
        task, family, version, label, False, model_id, None, None, None, reason,
        architecture=architecture, variant=variant, aliases=(model_id.replace("-", "_"),),
        declared_capabilities=capabilities,
    )


_CATALOG: tuple[ModelTaskCatalog, ...] = (
    ModelTaskCatalog(
        PerceptionTask.DETECTION,
        "Object Detection",
        (
            ModelFamilyCatalog(
                "YOLO",
                "YOLO",
                _YOLO_PROFILES,
            ),
            ModelFamilyCatalog(
                "DETR",
                "DETR",
                (
                    ProductionProfile(
                        PerceptionTask.DETECTION,
                        "DETR",
                        "detr",
                        "DETR",
                        True,
                        "detr-resnet-50",
                        "tta_detection_disagreement",
                        "transformers_directory",
                        False,
                        architecture="DETR",
                        variant="ResNet-50",
                        aliases=("DETR-R50", "DETR ResNet-50"),
                        checkpoint_kind="transformers_directory",
                        checkpoint_hint="Local Transformers DETR-R50 directory",
                        checkpoint_help="Cần thư mục Transformers local tương thích với DETR ResNet-50.",
                        accepted_checkpoint_layouts=("transformers_directory",),
                        declared_capabilities=(
                            ("suppression_mode", "NMS_FREE"),
                            ("pre_nms_output_available", False),
                            ("class_probabilities_available", True),
                            ("tta_compatible", True),
                        ),
                        semantic_config=(("model_type", "detr"), ("backbone", "resnet50")),
                        runtime_backend="transformers_detr",
                        task_semantics="nms_free_detection",
                    ),
                    ProductionProfile(
                        PerceptionTask.DETECTION,
                        "DETR",
                        "rt-detr",
                        "RT-DETR",
                        False,
                        None,
                        None,
                        None,
                        None,
                        "not_implemented",
                    ),
                ),
            ),
        ),
    ),
    ModelTaskCatalog(
        PerceptionTask.SEGMENTATION,
        "Segmentation",
        (
            ModelFamilyCatalog(
                "SegFormer",
                "SegFormer",
                (
                    ProductionProfile(
                        PerceptionTask.SEGMENTATION,
                        "SegFormer",
                        "b0-ade512",
                        "B0 / ADE512",
                        True,
                        "segformer-b0-ade512",
                        "pixel_entropy_gmm_all",
                        "transformers_directory",
                        True,
                        architecture="SegFormer",
                        variant="B0 / ADE512",
                        aliases=("SegFormer-B0", "SegFormer B0 ADE512"),
                        checkpoint_kind="transformers_directory",
                        checkpoint_hint="HF directory hoặc SegFormer B0/ADE512 .pth",
                        checkpoint_help=(
                            "Fleet Miner hỗ trợ 2 cách cung cấp checkpoint cho SegFormer B0 / ADE512:\n\n"
                            "1. Thư mục HuggingFace — khuyến nghị\n"
                            "Thư mục chứa cấu hình model, cấu hình xử lý ảnh và weights hợp lệ.\n\n"
                            "2. File .pth\n"
                            "File phải chứa state_dict tương thích đúng SegFormer B0 / ADE512 theo cấu trúc HuggingFace. "
                            "Không dùng checkpoint SegFormer B1/B2/B3/B4/B5 hoặc model segmentation khác.\n\n"
                            "Fleet Miner tự nhận biết thư mục hay file .pth; không cần chọn loại checkpoint thủ công."
                        ),
                        accepted_checkpoint_layouts=("transformers_directory", "hf_state_dict_pth"),
                        declared_capabilities=(
                            ("pixel_logits_available", True),
                            ("probability_map_available", True),
                        ),
                        semantic_config=(
                            ("model_type", "segformer"),
                            ("hidden_sizes", (32, 64, 160, 256)),
                        ),
                        runtime_backend="transformers_segformer",
                        task_semantics="semantic_segmentation",
                    ),
                    _segformer_profile(
                        version="b1-ade512", model_id="segformer-b1-ade512", variant="B1 / ADE20K 512",
                        signature=(("hidden_sizes", (64, 128, 320, 512)), ("depths", (2, 2, 2, 2)), ("decoder_hidden_size", 256), ("num_attention_heads", (1, 2, 5, 8))),
                    ),
                    _segformer_profile(
                        version="b2-ade512", model_id="segformer-b2-ade512", variant="B2 / ADE20K 512",
                        signature=(("hidden_sizes", (64, 128, 320, 512)), ("depths", (3, 4, 6, 3)), ("decoder_hidden_size", 768), ("num_attention_heads", (1, 2, 5, 8))),
                    ),
                    _segformer_profile(
                        version="b3-ade512", model_id="segformer-b3-ade512", variant="B3 / ADE20K 512",
                        signature=(("hidden_sizes", (64, 128, 320, 512)), ("depths", (3, 4, 18, 3)), ("decoder_hidden_size", 768), ("num_attention_heads", (1, 2, 5, 8))),
                    ),
                    _segformer_profile(
                        version="b4-ade512", model_id="segformer-b4-ade512", variant="B4 / ADE20K 512",
                        signature=(("hidden_sizes", (64, 128, 320, 512)), ("depths", (3, 8, 27, 3)), ("decoder_hidden_size", 768), ("num_attention_heads", (1, 2, 5, 8))),
                    ),
                ),
            ),
            ModelFamilyCatalog(
                "DeepLab", "DeepLab", (
                    _deeplabv3_profile(version="v3-resnet50", model_id="deeplabv3-resnet50", variant="ResNet-50"),
                    _deeplabv3_profile(version="v3-resnet101", model_id="deeplabv3-resnet101", variant="ResNet-101"),
                    _deeplabv3_profile(version="v3-mobilenet-v3-large", model_id="deeplabv3-mobilenet-v3-large", variant="MobileNetV3-Large"),
                    _unavailable_profile(
                        task=PerceptionTask.SEGMENTATION, family="DeepLab", version="v3plus-resnet50",
                        label="DeepLabV3+ / ResNet-50", model_id="deeplabv3plus-resnet50",
                        architecture="DeepLabV3+", variant="ResNet-50",
                        reason="No supported local checkpoint format proves DeepLabV3+ identity independently of DeepLabV3.",
                    ),
                ),
            ),
            ModelFamilyCatalog(
                "Mask2Former", "Mask2Former", (
                    *(
                        _unavailable_profile(
                            task=PerceptionTask.SEGMENTATION, family="Mask2Former", version=version,
                            label=label, model_id=model_id, architecture="Mask2Former", variant=variant,
                            reason="Semantic probability construction requires Model Risk validation.",
                            capabilities=(("pixel_logits_available", True), ("probability_map_available", True)),
                        )
                        for version, label, model_id, variant in (
                            ("swin-s-ade20k", "Swin-S / ADE20K", "mask2former-swin-s-ade20k", "Swin-S / ADE20K"),
                            ("swin-b-ade20k", "Swin-B / ADE20K", "mask2former-swin-b-ade20k", "Swin-B / ADE20K"),
                            ("swin-l-ade20k", "Swin-L / ADE20K", "mask2former-swin-l-ade20k", "Swin-L / ADE20K"),
                            ("swin-t-cityscapes", "Swin-T / Cityscapes", "mask2former-swin-t-cityscapes", "Swin-T / Cityscapes"),
                        )
                    ),
                ),
            ),
        ),
    ),
    ModelTaskCatalog(
        PerceptionTask.DEPTH,
        "Depth",
        (
            ModelFamilyCatalog(
                "Depth Anything",
                "Depth Anything",
                (
                    ProductionProfile(
                        PerceptionTask.DEPTH,
                        "Depth Anything",
                        "v2-small",
                        "V2 Small",
                        True,
                        "depth-anything-v2-small",
                        "tta_relative_disagreement",
                        "transformers_directory",
                        True,
                        architecture="Depth Anything V2",
                        variant="Small Relative",
                        aliases=("Depth Anything V2 Small", "Depth Anything V2 Small Relative"),
                        checkpoint_kind="transformers_directory",
                        checkpoint_hint="HF directory hoặc Depth Anything V2 Small .pth",
                        checkpoint_help=(
                            "Fleet Miner hỗ trợ 2 cách cung cấp checkpoint cho Depth Anything V2 Small:\n\n"
                            "1. Thư mục HuggingFace — khuyến nghị\n"
                            "Thư mục chứa cấu hình model, cấu hình xử lý ảnh và weights hợp lệ.\n\n"
                            "2. File .pth\n"
                            "File phải chứa state_dict tương thích đúng Depth Anything V2 Small theo cấu trúc HuggingFace. "
                            "Không dùng weights V2 Base, V2 Large, metric-depth hoặc model depth khác.\n\n"
                            "Fleet Miner tự nhận biết thư mục hay file .pth; không cần chọn loại checkpoint thủ công."
                        ),
                        accepted_checkpoint_layouts=("transformers_directory", "hf_state_dict_pth"),
                        declared_capabilities=(
                            ("depth_types", ("RELATIVE",)),
                            ("valid_mask_available", True),
                            ("tta_compatible", True),
                        ),
                        semantic_config=(
                            ("model_type", "depth_anything"),
                        ),
                        runtime_backend="transformers_depth",
                        task_semantics="depth",
                    ),
                    _relative_depth_profile(
                        version="v2-base", model_id="depth-anything-v2-base", variant="Base",
                        hidden_size=768, neck_hidden_sizes=(96, 192, 384, 768), reassemble_hidden_size=768,
                    ),
                    _relative_depth_profile(
                        version="v2-large", model_id="depth-anything-v2-large", variant="Large",
                        hidden_size=1024, neck_hidden_sizes=(256, 512, 1024, 1024), reassemble_hidden_size=1024,
                    ),
                    _unavailable_profile(
                        task=PerceptionTask.DEPTH, family="Depth Anything", version="v2-metric-small-indoor",
                        label="V2 Metric Small Indoor", model_id="depth-anything-v2-metric-small-indoor",
                        architecture="Depth Anything V2 Metric", variant="Small Indoor",
                        reason="Metric-depth TTA Model Risk configuration requires design approval.",
                        capabilities=(("depth_types", ("METRIC",)), ("valid_mask_available", True)),
                    ),
                    _unavailable_profile(
                        task=PerceptionTask.DEPTH, family="Depth Anything", version="v2-metric-small-outdoor",
                        label="V2 Metric Small Outdoor", model_id="depth-anything-v2-metric-small-outdoor",
                        architecture="Depth Anything V2 Metric", variant="Small Outdoor",
                        reason="Metric-depth TTA Model Risk configuration requires design approval.",
                        capabilities=(("depth_types", ("METRIC",)), ("valid_mask_available", True)),
                    ),
                ),
            ),
        ),
    ),
)


def list_model_catalog() -> tuple[ModelTaskCatalog, ...]:
    return _CATALOG


def get_production_profile_by_model_id(model_id: str) -> ProductionProfile:
    """Return the one supported profile for an exact runtime identity."""

    for task_catalog in _CATALOG:
        for family_catalog in task_catalog.families:
            for profile in family_catalog.versions:
                if profile.available and profile.model_id == model_id:
                    return profile
    raise ValueError(f"unsupported production model_id: {model_id!r}")


def _task_catalog(task: PerceptionTask) -> ModelTaskCatalog:
    for catalog in _CATALOG:
        if catalog.task is task:
            return catalog
    raise ValueError(f"unknown perception task: {getattr(task, 'value', task)!r}")


def _family_catalog(task: PerceptionTask, model_family: str) -> ModelFamilyCatalog:
    catalog = _task_catalog(task)
    for family in catalog.families:
        if family.family == model_family:
            return family
    available = ", ".join(family.label for family in catalog.families)
    raise ValueError(f"unknown model family {model_family!r} for {task.value}; families: {available}")


def model_families_for_task(task: PerceptionTask) -> tuple[ModelFamilyCatalog, ...]:
    return _task_catalog(task).families


def model_versions_for_family(task: PerceptionTask, model_family: str) -> tuple[ProductionProfile, ...]:
    return _family_catalog(task, model_family).versions


def supported_versions_for_family(task: PerceptionTask, model_family: str) -> tuple[ProductionProfile, ...]:
    return tuple(profile for profile in model_versions_for_family(task, model_family) if profile.available)


def get_model_version_profile(task: PerceptionTask, model_family: str, model_version: str) -> ProductionProfile:
    # Persisted runs used ``v11`` when yolo11s was the only supported YOLO
    # profile.  Keep that resolver-only alias out of the catalog UI.
    if task is PerceptionTask.DETECTION and model_family == "YOLO" and model_version == "v11":
        model_version = "yolo11s"
    versions = model_versions_for_family(task, model_family)
    for profile in versions:
        if profile.version == model_version:
            return profile
    known = ", ".join(profile.label for profile in versions)
    raise ValueError(
        f"unknown model version {model_version!r} for {task.value}/{model_family}; known versions: {known}"
    )


def get_production_profile(task: PerceptionTask, model_family: str, model_version: str) -> ProductionProfile:
    profile = get_model_version_profile(task, model_family, model_version)
    if profile.available:
        return profile
    supported = ", ".join(profile.label for profile in supported_versions_for_family(task, model_family))
    raise ValueError(
        f"model version {profile.label!r} is not supported for {task.value}/{model_family}; "
        f"supported versions: {supported or 'none'}"
    )


def validate_production_profile(
    *,
    task: PerceptionTask,
    model_family: str,
    model_version: str,
    model_id: str,
    declared_uncertainty_method: str | None = None,
) -> ProductionProfile:
    profile = get_production_profile(task, model_family, model_version)
    if model_id != profile.model_id:
        raise ValueError("runtime model_id does not match catalog selection")
    if declared_uncertainty_method is not None and declared_uncertainty_method != profile.uncertainty_method:
        raise ValueError(
            f"uncertainty method mismatch: {task.value}/{model_family}/{model_version} requires "
            f"{profile.uncertainty_method!r}, got {declared_uncertainty_method!r}"
        )
    return profile
