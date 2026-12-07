"""Production TTA executors backed by already-resolved perception adapters."""

from __future__ import annotations

from collections.abc import Callable

from PIL import Image, ImageEnhance, ImageOps

from fleet_miner.domain.models import FrameRecord, PredictionOutput
from fleet_miner.scoring.model_risk.contracts import TTAPass, TTAPolicy, TTATransform, TTATransformKind

TTA_POLICY_V1_CONFIG_VERSION = "tta-policy-v1-original-flip-brightness-1.1-contrast-1.1"
TTAProgressCallback = Callable[[FrameRecord, int, int], None]


class ProductionTTAError(RuntimeError):
    """Raised when a production TTA pass cannot be produced."""


def _transform(image: Image.Image, transform: TTATransform) -> Image.Image:
    kind = transform.kind
    if kind is TTATransformKind.ORIGINAL:
        return image.copy()
    if kind is TTATransformKind.HORIZONTAL_FLIP:
        return ImageOps.mirror(image)
    if kind is TTATransformKind.BRIGHTNESS:
        return ImageEnhance.Brightness(image).enhance(float(transform.factor))
    if kind is TTATransformKind.CONTRAST:
        return ImageEnhance.Contrast(image).enhance(float(transform.factor))
    raise ProductionTTAError(f"unsupported production TTA transform: {kind}")


def _passes(
    *,
    frame: FrameRecord,
    image_loader: Callable[[FrameRecord], Image.Image],
    policy: TTAPolicy,
    predict_image: Callable[[FrameRecord, Image.Image], PredictionOutput],
    canonical_prediction: PredictionOutput,
    progress_callback: TTAProgressCallback | None = None,
) -> tuple[TTAPass, ...]:
    image = image_loader(frame)
    result: list[TTAPass] = []
    for pass_index, transform in enumerate(policy.transforms, start=1):
        transformed = _transform(image, transform)
        output = canonical_prediction if transform.kind is TTATransformKind.ORIGINAL else predict_image(frame, transformed)
        result.append(
            TTAPass(
                transform=transform,
                output=output,
                canvas_width=transformed.width,
                canvas_height=transformed.height,
            )
        )
        if progress_callback is not None:
            progress_callback(frame, pass_index, len(policy.transforms))
    return tuple(result)


class ProductionDetectionTTAExecutor:
    """Execute detection TTA through one cached NMS-free detection adapter."""

    def __init__(self, *, adapter, image_loader: Callable[[FrameRecord], Image.Image], progress_callback: TTAProgressCallback | None = None) -> None:
        self._adapter = adapter
        self._image_loader = image_loader
        self._progress_callback = progress_callback

    def run(self, frame: FrameRecord, policy: TTAPolicy, *, canonical_prediction: PredictionOutput) -> tuple[TTAPass, ...]:
        if self._adapter is None or not hasattr(self._adapter, "predict_transformed_image"):
            raise ProductionTTAError("production detection TTA adapter is unavailable")
        return _passes(
            frame=frame,
            image_loader=self._image_loader,
            policy=policy,
            predict_image=self._adapter.predict_transformed_image,
            canonical_prediction=canonical_prediction,
            progress_callback=self._progress_callback,
        )


class ProductionDepthTTAExecutor:
    """Execute depth TTA through one cached Depth Anything adapter backend."""

    def __init__(self, *, adapter, image_loader: Callable[[FrameRecord], Image.Image], progress_callback: TTAProgressCallback | None = None) -> None:
        self._adapter = adapter
        self._image_loader = image_loader
        self._progress_callback = progress_callback

    def run(self, frame: FrameRecord, policy: TTAPolicy, *, canonical_prediction: PredictionOutput) -> tuple[TTAPass, ...]:
        if self._adapter is None or not hasattr(self._adapter, "predict_transformed_image"):
            raise ProductionTTAError("production Depth Anything TTA adapter is unavailable")
        return _passes(
            frame=frame,
            image_loader=self._image_loader,
            policy=policy,
            predict_image=self._adapter.predict_transformed_image,
            canonical_prediction=canonical_prediction,
            progress_callback=self._progress_callback,
        )
