"""Fail-closed Review artifact resolution and browser-safe rendering."""

from __future__ import annotations

import colorsys
import hashlib
import io
import json
import mimetypes
from collections.abc import Mapping
from pathlib import Path

from fleet_miner.application.ports import ReviewArtifactSnapshot, SegmentationLegendItemSnapshot
from fleet_miner.local_uri import LocalURIError, is_windows_absolute_path, local_path_from_uri


class ReviewArtifactUnavailableError(FileNotFoundError):
    """The requested candidate artifact is absent or not safely resolvable."""


class ReviewArtifactMalformedError(ValueError):
    """The artifact exists but cannot be rendered safely."""


_is_windows_absolute_path = is_windows_absolute_path


# Standard ADE20K semantic-segmentation palette. Class 0 is wall for the
# application-owned SegFormer recipe, so this omits ADE20K's background entry.
_ADE20K_PALETTE: tuple[tuple[int, int, int], ...] = (
    (120, 120, 120), (180, 120, 120), (6, 230, 230), (80, 50, 50), (4, 200, 3),
    (120, 120, 80), (140, 140, 140), (204, 5, 255), (230, 230, 230), (4, 250, 7),
    (224, 5, 255), (235, 255, 7), (150, 5, 61), (120, 120, 70), (8, 255, 51),
    (255, 6, 82), (143, 255, 140), (204, 255, 4), (255, 51, 7), (204, 70, 3),
    (0, 102, 200), (61, 230, 250), (255, 6, 51), (11, 102, 255), (255, 7, 71),
    (255, 9, 224), (9, 7, 230), (220, 220, 220), (255, 9, 92), (112, 9, 255),
    (8, 255, 214), (7, 255, 224), (255, 184, 6), (10, 255, 71), (255, 41, 10),
    (7, 255, 255), (224, 255, 8), (102, 8, 255), (255, 61, 6), (255, 194, 7),
    (255, 122, 8), (0, 255, 20), (255, 8, 41), (255, 5, 153), (6, 51, 255),
    (235, 12, 255), (160, 150, 20), (0, 163, 255), (140, 140, 140), (250, 10, 15),
    (20, 255, 0), (31, 255, 0), (255, 31, 0), (255, 224, 0), (153, 255, 0),
    (0, 0, 255), (255, 71, 0), (0, 235, 255), (0, 173, 255), (31, 0, 255),
    (11, 200, 200), (255, 82, 0), (0, 255, 245), (0, 61, 255), (0, 255, 112),
    (0, 255, 133), (255, 0, 0), (255, 163, 0), (255, 102, 0), (194, 255, 0),
    (0, 143, 255), (51, 255, 0), (0, 82, 255), (0, 255, 41), (0, 255, 173),
    (10, 0, 255), (173, 255, 0), (0, 255, 153), (255, 92, 0), (255, 0, 255),
    (255, 0, 245), (255, 0, 102), (255, 173, 0), (255, 0, 20), (255, 184, 184),
    (0, 31, 255), (0, 255, 61), (0, 71, 255), (255, 0, 204), (0, 255, 194),
    (0, 255, 82), (0, 10, 255), (0, 112, 255), (51, 0, 255), (0, 194, 255),
    (0, 122, 255), (0, 255, 163), (255, 153, 0), (0, 255, 10), (255, 112, 0),
    (143, 255, 0), (82, 0, 255), (163, 255, 0), (255, 235, 0), (8, 184, 170),
    (133, 0, 255), (0, 255, 92), (184, 0, 255), (255, 0, 31), (0, 184, 255),
    (0, 214, 255), (255, 0, 112), (92, 255, 0), (0, 224, 255), (112, 224, 255),
    (70, 184, 160), (163, 0, 255), (153, 0, 255), (71, 255, 0), (255, 0, 163),
    (255, 204, 0), (255, 0, 143), (0, 255, 235), (133, 255, 0), (255, 0, 235),
    (245, 0, 255), (255, 0, 122), (255, 245, 0), (10, 190, 212), (214, 255, 0),
    (0, 204, 255), (20, 0, 255), (255, 255, 0), (0, 153, 255), (0, 41, 255),
    (0, 255, 204), (41, 0, 255), (41, 255, 0), (173, 0, 255), (0, 245, 255),
    (71, 0, 255), (122, 0, 255), (0, 255, 184), (0, 92, 255), (184, 255, 0),
    (0, 133, 255), (255, 214, 0), (25, 194, 194), (102, 255, 0), (92, 0, 255),
)


def _local_path_from_uri(uri: str) -> Path:
    try:
        return local_path_from_uri(uri)
    except LocalURIError as exc:
        raise ReviewArtifactUnavailableError(str(exc)) from exc


class ReviewArtifactResolver:
    _KINDS = ("source", "segmentation_mask", "segmentation_probability_map", "depth_preview")

    def __init__(self, *, artifact_root: Path, data_root: Path) -> None:
        self._artifact_root = artifact_root.expanduser().resolve()
        self._data_root = data_root.expanduser().resolve()

    def describe(
        self,
        *,
        run_id: str,
        dataset_id: str,
        frame_id: str,
        record: Mapping[str, object],
        dataset_root_uri: str | None = None,
    ) -> tuple[ReviewArtifactSnapshot, ...]:
        result: list[ReviewArtifactSnapshot] = []
        for kind in self._applicable_kinds(record):
            try:
                self._resolve_path(kind, record, dataset_root_uri=dataset_root_uri)
            except ReviewArtifactUnavailableError:
                result.append(ReviewArtifactSnapshot(artifact_type=kind, available=False, reason="unavailable"))
                continue
            result.append(
                ReviewArtifactSnapshot(
                    artifact_type=kind,
                    available=True,
                    href=(
                        f"/api/runs/{run_id}/review/candidates/{frame_id}/artifacts/{kind}"
                        f"?dataset_id={dataset_id}"
                    ),
                )
            )
        return tuple(result)

    def render(
        self,
        *,
        artifact_type: str,
        record: Mapping[str, object],
        dataset_root_uri: str | None = None,
        model_id: str | None = None,
    ) -> tuple[bytes, str]:
        path = self._resolve_path(artifact_type, record, dataset_root_uri=dataset_root_uri)
        if artifact_type == "source":
            media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            return path.read_bytes(), media_type
        if artifact_type == "segmentation_probability_map":
            return path.read_bytes(), "application/x-npy"
        try:
            import numpy as np
            from PIL import Image

            if artifact_type == "segmentation_mask":
                class_ids = self._load_segmentation_class_ids(path)
                try:
                    source_path = self._resolve_path("source", record, dataset_root_uri=dataset_root_uri)
                    with Image.open(source_path) as source:
                        source_size = source.size
                    if (class_ids.shape[1], class_ids.shape[0]) != source_size:
                        class_ids = np.asarray(
                            Image.fromarray(class_ids.astype("int32"), mode="I").resize(
                                source_size,
                                Image.Resampling.NEAREST,
                            ),
                            dtype="int64",
                        )
                except (OSError, ReviewArtifactUnavailableError):
                    # Preserve review access when the source is unavailable.
                    pass
                image = Image.fromarray(self._colorize_class_ids(class_ids, model_id=model_id), mode="RGB")
            else:
                array = np.load(path, allow_pickle=False)
                if array.size == 0:
                    raise ReviewArtifactMalformedError("artifact array is empty")
                array = np.asarray(array).squeeze()
                if array.ndim != 2:
                    raise ReviewArtifactMalformedError("artifact array must be two-dimensional")
                finite = np.isfinite(array)
                if not finite.any():
                    raise ReviewArtifactMalformedError("depth artifact contains no finite values")
                values = array.astype("float32")
                low = float(values[finite].min())
                high = float(values[finite].max())
                scale = 1.0 if high <= low else 255.0 / (high - low)
                image = Image.fromarray(((values - low) * scale).clip(0, 255).astype("uint8"), mode="L")
            output = io.BytesIO()
            image.save(output, format="PNG")
            return output.getvalue(), "image/png"
        except ReviewArtifactMalformedError:
            raise
        except Exception as error:
            raise ReviewArtifactMalformedError("artifact could not be rendered") from error

    def resolve_source_path(self, *, record: Mapping[str, object], dataset_root_uri: str | None = None) -> Path:
        return self._resolve_path("source", record, dataset_root_uri=dataset_root_uri)

    def segmentation_legend(
        self,
        *,
        record: Mapping[str, object],
        model_id: str | None,
    ) -> tuple[SegmentationLegendItemSnapshot, ...]:
        import numpy as np

        perception = record.get("perception_output")
        if not isinstance(perception, Mapping) or perception.get("task_type") != "segmentation":
            return ()
        try:
            class_ids = self._load_segmentation_class_ids(self._resolve_path("segmentation_mask", record))
        except (ReviewArtifactUnavailableError, ReviewArtifactMalformedError):
            return ()
        labels = self._segmentation_labels(model_id)
        return tuple(
            SegmentationLegendItemSnapshot(
                class_id=class_id,
                class_name=labels.get(class_id, f"Class {class_id}"),
                color=self._color_hex(class_id, model_id=model_id),
            )
            for class_id in sorted(int(value) for value in np.unique(class_ids))
        )

    def write_labeling_segmentation_mask(self, *, job_id: str, frame_id: str, fingerprint: str, mask: object) -> Path:
        """Persist a managed, versioned class-ID PNG without touching user labels."""
        import numpy as np
        from PIL import Image

        value = np.asarray(mask)
        if value.ndim != 2 or value.dtype.kind not in {"u", "i"} or value.size == 0 or int(value.min()) < 0:
            raise ReviewArtifactMalformedError("canonical segmentation mask must be a non-negative two-dimensional integer array")
        maximum = int(value.max())
        if maximum > 65535:
            raise ReviewArtifactMalformedError("canonical segmentation class ID exceeds PNG 16-bit range")
        digest = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
        path = self._artifact_root / "labeling" / job_id / frame_id / f"segmentation-mask-{digest}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(value.astype("uint16"), mode="I;16").save(path, format="PNG")
        return path.resolve()

    @staticmethod
    def _load_segmentation_class_ids(path: Path):
        import numpy as np

        value = np.asarray(np.load(path, allow_pickle=False))
        if value.size == 0 or value.ndim != 2 or value.dtype.kind not in {"u", "i"}:
            raise ReviewArtifactMalformedError("segmentation mask must be a non-empty two-dimensional integer array")
        if int(value.min()) < 0 or int(value.max()) > 2_147_483_647:
            raise ReviewArtifactMalformedError("segmentation class IDs must be non-negative 32-bit integers")
        return value.astype("int64", copy=False)

    @staticmethod
    def _colorize_class_ids(class_ids, *, model_id: str | None):
        import numpy as np

        rgb = np.empty((*class_ids.shape, 3), dtype="uint8")
        for class_id in np.unique(class_ids):
            rgb[class_ids == class_id] = ReviewArtifactResolver._color_for_class(
                int(class_id), model_id=model_id
            )
        return rgb

    @staticmethod
    def _color_for_class(class_id: int, *, model_id: str | None) -> tuple[int, int, int]:
        if model_id == "segformer-b0-ade512" and class_id < len(_ADE20K_PALETTE):
            return _ADE20K_PALETTE[class_id]
        hue = (class_id * 137.508) % 360.0
        red, green, blue = colorsys.hsv_to_rgb(hue / 360.0, 0.72, 0.9)
        return round(red * 255), round(green * 255), round(blue * 255)

    @staticmethod
    def _color_hex(class_id: int, *, model_id: str | None) -> str:
        return "#{:02X}{:02X}{:02X}".format(*ReviewArtifactResolver._color_for_class(class_id, model_id=model_id))

    @staticmethod
    def _segmentation_labels(model_id: str | None) -> dict[int, str]:
        if not model_id:
            return {}
        recipe_root = Path(__file__).resolve().parents[1] / "model_recipes"
        config_path = (recipe_root / model_id / "config.json").resolve()
        if recipe_root not in config_path.parents:
            return {}
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        raw_labels = config.get("id2label") if isinstance(config, Mapping) else None
        if not isinstance(raw_labels, Mapping):
            return {}
        labels: dict[int, str] = {}
        for raw_id, raw_label in raw_labels.items():
            try:
                class_id = int(raw_id)
            except (TypeError, ValueError):
                continue
            if class_id >= 0 and isinstance(raw_label, str) and raw_label.strip():
                labels[class_id] = raw_label.strip()
        return labels

    def _resolve_path(
        self,
        artifact_type: str,
        record: Mapping[str, object],
        *,
        dataset_root_uri: str | None = None,
    ) -> Path:
        if artifact_type not in self._KINDS:
            raise ReviewArtifactUnavailableError("unsupported artifact type")
        uri: object | None
        if artifact_type == "source":
            frame = record.get("frame")
            uri = frame.get("image_uri") if isinstance(frame, Mapping) else None
            roots = (self._data_root, *self._extra_root(dataset_root_uri))
        else:
            perception = record.get("perception_output")
            if not isinstance(perception, Mapping):
                raise ReviewArtifactUnavailableError("perception output is unavailable")
            ref_key = {
                "segmentation_mask": "mask_ref",
                "segmentation_probability_map": "probability_map_ref",
                "depth_preview": "depth_map_ref",
            }[artifact_type]
            reference = perception.get(ref_key)
            uri = reference.get("uri") if isinstance(reference, Mapping) else None
            roots = (self._artifact_root,)
        if not isinstance(uri, str) or not uri:
            raise ReviewArtifactUnavailableError("artifact reference is unavailable")
        path = _local_path_from_uri(uri).expanduser().resolve()
        if not path.is_file() or not any(path == root or root in path.parents for root in roots):
            raise ReviewArtifactUnavailableError("artifact is outside the allowed roots")
        return path

    @staticmethod
    def _applicable_kinds(record: Mapping[str, object]) -> tuple[str, ...]:
        perception = record.get("perception_output")
        if not isinstance(perception, Mapping):
            return ("source",)
        task = perception.get("task_type")
        if task == "segmentation":
            kinds = ["source", "segmentation_mask"]
            if perception.get("probability_map_ref") is not None:
                kinds.append("segmentation_probability_map")
            return tuple(kinds)
        if task == "depth":
            return ("source", "depth_preview")
        return ("source",)

    @staticmethod
    def _extra_root(dataset_root_uri: str | None) -> tuple[Path, ...]:
        if not dataset_root_uri:
            return ()
        try:
            root = _local_path_from_uri(dataset_root_uri).expanduser().resolve()
        except ReviewArtifactUnavailableError:
            return ()
        return (root,)
