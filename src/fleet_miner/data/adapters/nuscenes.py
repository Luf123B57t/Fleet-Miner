"""Direct JSON metadata adapter for the nuScenes CAM_FRONT MVP."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from fleet_miner.data.adapters.base import DatasetAdapter
from fleet_miner.data.errors import DataSourceError
from fleet_miner.data.models import SourceFrame, SourceItemError


class NuScenesAdapter(DatasetAdapter):
    def __init__(self, profile: Mapping[str, Any], root: Path) -> None:
        self.profile = profile
        self.root = root.resolve()

    def _load_table(self, metadata_root: Path, name: str) -> list[dict[str, Any]]:
        path = metadata_root / f"{name}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise DataSourceError(f"nuScenes required metadata table '{path}' is unavailable: {error}") from error
        if not isinstance(payload, list):
            raise DataSourceError(f"nuScenes metadata table '{path}' must contain an array")
        return payload

    def iter_source_frames(self) -> Iterable[SourceFrame | SourceItemError]:
        options = self.profile["source_options"]
        metadata_root = self.root / options["version"]
        tables = {name: self._load_table(metadata_root, name) for name in ("sample_data", "sample", "scene", "calibrated_sensor", "sensor")}
        samples = {item.get("token"): item for item in tables["sample"]}
        scene_tokens = {item.get("token") for item in tables["scene"] if isinstance(item.get("token"), str) and item["token"]}
        calibrated = {item.get("token"): item for item in tables["calibrated_sensor"]}
        sensors = {item.get("token"): item for item in tables["sensor"]}
        native_channel = options["native_camera_channel"]
        for item in sorted(tables["sample_data"], key=lambda value: str(value.get("token", ""))):
            token = item.get("token")
            source_ref = f"sample_data token {token}"
            calibration = calibrated.get(item.get("calibrated_sensor_token"))
            if calibration is None:
                yield SourceItemError("MISSING_REFERENCE", "calibrated_sensor_token does not resolve", source_ref, "calibrated_sensor_token", token)
                continue
            sensor = sensors.get(calibration.get("sensor_token"))
            if sensor is None:
                yield SourceItemError("MISSING_REFERENCE", "sensor_token does not resolve", source_ref, "calibrated_sensor_token", token)
                continue
            if sensor.get("channel") != native_channel:
                continue
            sample = samples.get(item.get("sample_token"))
            if sample is None:
                yield SourceItemError("MISSING_REFERENCE", "sample_token does not resolve", source_ref, "sample_token", token)
                continue
            scene_token = sample.get("scene_token")
            if not isinstance(scene_token, str) or scene_token not in scene_tokens:
                yield SourceItemError("MISSING_REFERENCE", "scene_token does not resolve", source_ref, "scene_token", token)
                continue
            filename = item.get("filename")
            if not isinstance(filename, str) or not filename:
                yield SourceItemError("INVALID_FIELD", "sample_data.filename must be non-empty", source_ref, "filename", token)
                continue
            yield SourceFrame(
                dataset_id=self.profile["dataset_id"],
                native_id=str(token),
                image_uri=filename.replace("\\", "/"),
                sample_id=str(item.get("sample_token")),
                scene=scene_token,
                timestamp=item.get("timestamp"),
                camera_channel="CAM_FRONT",
                prev_native_id=item.get("prev") or None,
                next_native_id=item.get("next") or None,
                metadata={"native_camera_name": native_channel},
                source_ref=source_ref,
            )
