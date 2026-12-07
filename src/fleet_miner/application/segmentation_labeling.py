"""Provider-native segmentation annotations to Fleet Miner class-id masks."""

from __future__ import annotations

import base64
import io
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from xml.etree import ElementTree

import numpy as np
from PIL import Image, ImageDraw


class SegmentationLabelingError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class CanonicalSegmentation:
    mask: np.ndarray
    mapping: dict[str, int]
    mapping_identity: str


def _mapping_identity(provider: str, mapping: Mapping[str, int]) -> str:
    import hashlib
    import json

    return hashlib.sha256(json.dumps({"provider": provider, "mapping": mapping}, sort_keys=True).encode()).hexdigest()


def label_mapping(provider: str, project_raw: Mapping[str, Any]) -> dict[str, int]:
    if provider == "CVAT":
        labels = project_raw.get("labels")
        result: dict[str, int] = {}
        if isinstance(labels, list):
            for item in labels:
                if not isinstance(item, Mapping) or not isinstance(item.get("name"), str):
                    continue
                try:
                    value = int(item.get("id"))
                except (TypeError, ValueError):
                    continue
                if not 1 <= value <= 65535:
                    raise SegmentationLabelingError("SEGMENTATION_LABEL_MAPPING_UNAVAILABLE")
                result[str(item["name"])] = value
        if not result:
            raise SegmentationLabelingError("SEGMENTATION_LABEL_MAPPING_UNAVAILABLE")
        return result

    if provider != "LABEL_STUDIO":
        raise SegmentationLabelingError("SEGMENTATION_LABEL_MAPPING_UNAVAILABLE")
    raw = project_raw.get("label_config")
    if not isinstance(raw, str):
        raise SegmentationLabelingError("SEGMENTATION_LABEL_MAPPING_UNAVAILABLE")
    try:
        root = ElementTree.fromstring(raw)
    except ElementTree.ParseError as error:
        raise SegmentationLabelingError("SEGMENTATION_LABEL_MAPPING_UNAVAILABLE") from error
    image_names = {item.get("name") for item in root.iter() if item.tag == "Image" and str(item.get("value", "")).startswith("$")}
    result: dict[str, int] = {}
    for control in root.iter():
        if control.tag not in {"BrushLabels", "BitmaskLabels", "PolygonLabels"} or control.get("toName") not in image_names:
            continue
        for child in control:
            label = child.get("value")
            if isinstance(label, str) and label and label not in result:
                result[label] = len(result) + 1
    if not result:
        raise SegmentationLabelingError("SEGMENTATION_LABEL_MAPPING_UNAVAILABLE")
    return result


def canonicalize(provider: str, payload: Mapping[str, Any], *, width: int, height: int, mapping: dict[str, int]) -> CanonicalSegmentation:
    if width <= 0 or height <= 0:
        raise SegmentationLabelingError("SEGMENTATION_SHAPE_MISMATCH")
    mask = np.zeros((height, width), dtype=np.uint16)
    if provider == "CVAT":
        _cvat(mask, payload, mapping)
    elif provider == "LABEL_STUDIO":
        _label_studio(mask, payload, mapping)
    else:
        raise SegmentationLabelingError("SEGMENTATION_LABEL_MAPPING_UNAVAILABLE")
    return CanonicalSegmentation(mask, mapping, _mapping_identity(provider, mapping))


def _label_id(value: object, mapping: Mapping[str, int]) -> int:
    if isinstance(value, int) and 1 <= value <= 65535:
        return value
    if isinstance(value, str) and value in mapping:
        return mapping[value]
    raise SegmentationLabelingError("SEGMENTATION_LABEL_MAPPING_UNAVAILABLE")


def _polygon(mask: np.ndarray, points: list[tuple[float, float]], value: int) -> None:
    if len(points) < 3:
        raise SegmentationLabelingError("SEGMENTATION_POLYGON_INVALID")
    image = Image.fromarray(mask, mode="I;16")
    ImageDraw.Draw(image).polygon(points, fill=value)
    mask[:, :] = np.asarray(image, dtype=np.uint16)


def _decode_label_studio_brush_rle(rle: list[int]) -> np.ndarray:
    """Decode Label Studio's documented brush RLE with its maintained SDK."""
    from label_studio_sdk.converter.brush import decode_rle

    return np.asarray(decode_rle(rle), dtype=np.uint8)


def _cvat(mask: np.ndarray, payload: Mapping[str, Any], mapping: Mapping[str, int]) -> None:
    shapes = payload.get("shapes", [])
    if not isinstance(shapes, list):
        return
    ordered = sorted((item for item in shapes if isinstance(item, Mapping)), key=lambda item: (int(item.get("z_order", 0)), str(item.get("id", ""))))
    reverse = {str(value): key for key, value in mapping.items()}
    for shape in ordered:
        kind = str(shape.get("type", "")).lower()
        if kind not in {"polygon", "mask"}:
            continue
        label = shape.get("label")
        if label is None:
            label = reverse.get(str(shape.get("label_id")))
        class_id = _label_id(label, mapping)
        if kind == "polygon":
            values = shape.get("points", [])
            if not isinstance(values, list) or len(values) % 2:
                raise SegmentationLabelingError("SEGMENTATION_POLYGON_INVALID")
            _polygon(mask, [(float(values[index]), float(values[index + 1])) for index in range(0, len(values), 2)], class_id)
        elif kind == "mask":
            _cvat_rle(mask, shape, class_id)


def _cvat_rle(mask: np.ndarray, shape: Mapping[str, Any], value: int) -> None:
    rle = shape.get("rle")
    if not isinstance(rle, list) or len(rle) < 5:
        raise SegmentationLabelingError("SEGMENTATION_MASK_INVALID")
    try:
        left, top, width, height = (int(item) for item in rle[-4:])
        counts = [int(item) for item in rle[:-4]]
    except (TypeError, ValueError) as error:
        raise SegmentationLabelingError("SEGMENTATION_MASK_INVALID") from error
    if width <= 0 or height <= 0 or left < 0 or top < 0 or left + width > mask.shape[1] or top + height > mask.shape[0]:
        raise SegmentationLabelingError("SEGMENTATION_SHAPE_MISMATCH")
    flat = np.zeros(width * height, dtype=bool)
    position, enabled = 0, False
    for count in counts:
        if count < 0 or position + count > flat.size:
            raise SegmentationLabelingError("SEGMENTATION_MASK_INVALID")
        if enabled:
            flat[position:position + count] = True
        position += count
        enabled = not enabled
    if position != flat.size:
        raise SegmentationLabelingError("SEGMENTATION_MASK_INVALID")
    region = flat.reshape((height, width))
    mask[top:top + height, left:left + width][region] = value


def _label_studio(mask: np.ndarray, payload: Mapping[str, Any], mapping: Mapping[str, int]) -> None:
    annotations = payload.get("annotations", [])
    if not isinstance(annotations, list):
        return
    for annotation in sorted((item for item in annotations if isinstance(item, Mapping)), key=lambda item: (str(item.get("created_at", "")), str(item.get("id", "")))):
        results = annotation.get("result", [])
        if not isinstance(results, list):
            continue
        for item in results:
            if not isinstance(item, Mapping):
                continue
            kind, value = str(item.get("type", "")).lower(), item.get("value")
            if not isinstance(value, Mapping):
                continue
            labels = value.get(kind)
            if not isinstance(labels, list) or not labels or not isinstance(labels[0], str):
                continue
            class_id = _label_id(labels[0], mapping)
            original_width, original_height = item.get("original_width"), item.get("original_height")
            try:
                original_width = None if original_width is None else int(original_width)
                original_height = None if original_height is None else int(original_height)
            except (TypeError, ValueError) as error:
                raise SegmentationLabelingError("SEGMENTATION_SHAPE_MISMATCH") from error
            if original_width not in (None, mask.shape[1]) or original_height not in (None, mask.shape[0]):
                raise SegmentationLabelingError("SEGMENTATION_SHAPE_MISMATCH")
            if kind == "polygonlabels":
                points = value.get("points", [])
                if not isinstance(points, list):
                    raise SegmentationLabelingError("SEGMENTATION_POLYGON_INVALID")
                _polygon(mask, [(float(point[0]) * mask.shape[1] / 100.0, float(point[1]) * mask.shape[0] / 100.0) for point in points if isinstance(point, list) and len(point) == 2], class_id)
            elif kind == "bitmasklabels":
                encoded = value.get("image") or value.get("mask")
                if not isinstance(encoded, str):
                    raise SegmentationLabelingError("SEGMENTATION_MASK_INVALID")
                raw = base64.b64decode(encoded.split(",", 1)[-1], validate=True)
                with Image.open(io.BytesIO(raw)) as image:
                    region = np.asarray(image.convert("RGBA"))[:, :, 3] > 0
                if region.shape != mask.shape:
                    raise SegmentationLabelingError("SEGMENTATION_SHAPE_MISMATCH")
                mask[region] = class_id
            elif kind == "brushlabels":
                rle = value.get("rle")
                if not isinstance(rle, list):
                    raise SegmentationLabelingError("SEGMENTATION_MASK_INVALID")
                try:
                    decoded = _decode_label_studio_brush_rle(rle)
                    region = decoded.reshape((mask.shape[0], mask.shape[1], 4))[:, :, 3] > 0
                except (IndexError, TypeError, ValueError) as error:
                    raise SegmentationLabelingError("SEGMENTATION_MASK_INVALID") from error
                mask[region] = class_id
