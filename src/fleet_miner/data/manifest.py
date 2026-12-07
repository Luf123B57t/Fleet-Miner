"""Canonical dataset profile and manifest validation for production ingestion."""

from __future__ import annotations

import copy
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from PIL import Image, UnidentifiedImageError

from fleet_miner.data.errors import DatasetValidationError
from fleet_miner.data.identity import generate_frame_id
from fleet_miner.data.models import SourceFrame
from fleet_miner.domain.models import FrameRecord
from fleet_miner.local_uri import LocalURIError, normalize_user_path_input

ALLOWED_SOURCE_TYPES = {
    "nuscenes",
    "bdd100k",
    "waymo_open",
    "folder",
    "custom_manifest",
    "canonical_manifest",
    "kitti_depth",
}
BUILT_IN_SOURCE_TYPES = {"nuscenes", "bdd100k", "waymo_open"}
CUSTOM_EXECUTABLE_FIELDS = {"python_module", "python_file", "plugin_path", "exec", "command", "shell", "callable"}
ENV_PLACEHOLDER = re.compile(r"^\$\{([A-Z][A-Z0-9_]*)\}$")
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCHEMA_PATH = ROOT / "schemas" / "dataset_manifest.schema.json"


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise DatasetValidationError(f"Unable to load profile '{path}': {error}") from error
    if not isinstance(payload, dict):
        raise DatasetValidationError(f"Profile '{path}' must contain a YAML object")
    return payload


def load_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetValidationError(f"Unable to load manifest '{path}': {error}") from error
    if not isinstance(payload, dict):
        raise DatasetValidationError(f"Manifest '{path}' must contain a JSON object")
    return payload


def _require_non_empty_string(profile: Mapping[str, Any], field: str) -> None:
    if not isinstance(profile.get(field), str) or not profile[field].strip():
        raise DatasetValidationError(f"Profile field '{field}' must be a non-empty string")


def _find_prohibited_key(value: Any, location: str = "") -> str | None:
    if isinstance(value, dict):
        for key, nested in value.items():
            current = f"{location}.{key}" if location else str(key)
            if key in CUSTOM_EXECUTABLE_FIELDS:
                return current
            if forbidden := _find_prohibited_key(nested, current):
                return forbidden
    elif isinstance(value, list):
        for index, nested in enumerate(value):
            if forbidden := _find_prohibited_key(nested, f"{location}[{index}]"):
                return forbidden
    return None


def validate_profile(profile: Mapping[str, Any]) -> None:
    for field in ("profile_id", "display_name", "dataset_id", "root_uri"):
        _require_non_empty_string(profile, field)
    if profile.get("profile_version") != "1.0":
        raise DatasetValidationError("Profile field 'profile_version' must equal '1.0'")
    for field in ("built_in", "developer_mode"):
        if not isinstance(profile.get(field), bool):
            raise DatasetValidationError(f"Profile field '{field}' must be a boolean")
    source_type = profile.get("source_type")
    if source_type not in ALLOWED_SOURCE_TYPES:
        raise DatasetValidationError(f"Profile field 'source_type' is invalid: {source_type!r}")
    for field in ("camera_channels",):
        if not isinstance(profile.get(field), list):
            raise DatasetValidationError(f"Profile field '{field}' must be a list")
    for field in ("source_options", "capabilities"):
        if not isinstance(profile.get(field), dict):
            raise DatasetValidationError(f"Profile field '{field}' must be an object")
    task_capabilities = profile.get("task_capabilities")
    if task_capabilities is not None:
        if not isinstance(task_capabilities, list) or len(task_capabilities) != len(set(task_capabilities)):
            raise DatasetValidationError("Profile field 'task_capabilities' must be a duplicate-free list or null")
        if any(task not in {"detection", "segmentation", "depth"} for task in task_capabilities):
            raise DatasetValidationError("Profile field 'task_capabilities' contains an unsupported task")
    if source_type in BUILT_IN_SOURCE_TYPES and (not profile["built_in"] or profile["developer_mode"]):
        raise DatasetValidationError(f"Built-in profile '{source_type}' requires built_in=true and developer_mode=false")
    if source_type == "custom_manifest":
        if profile["built_in"] or not profile["developer_mode"]:
            raise DatasetValidationError("Custom manifest profile requires built_in=false and developer_mode=true")
        options = profile["source_options"]
        mapping = options.get("mapping")
        if not isinstance(mapping, dict) or not isinstance(mapping.get("image_uri"), str) or not mapping["image_uri"].strip():
            raise DatasetValidationError("Custom profile field 'source_options.mapping.image_uri' must be a non-empty string")
        if options.get("input_format") not in {"csv", "json", "jsonl"}:
            raise DatasetValidationError("Custom profile field 'source_options.input_format' must be csv, json, or jsonl")
        if options.get("timestamp_unit") not in {"us", "ms", "s", "iso8601"}:
            raise DatasetValidationError("Custom profile field 'source_options.timestamp_unit' must be us, ms, s, or iso8601")
        if forbidden := _find_prohibited_key(profile):
            raise DatasetValidationError(f"Custom profile cannot contain executable field '{forbidden}'")


def load_schema(path: Path = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise DatasetValidationError(f"Unable to load schema '{path}': {error}") from error
    if not isinstance(schema, dict):
        raise DatasetValidationError(f"Schema '{path}' must contain a JSON object")
    return schema


def normalize_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Read legacy v1 manifests through a separated in-memory v2 normalization."""
    normalized = copy.deepcopy(dict(manifest))
    if normalized.get("schema_version") == "1.0":
        normalized["schema_version"] = "2.0.0"
        for frame in normalized.get("frames", []):
            if isinstance(frame, dict) and "scene_id" in frame:
                frame["scene"] = frame.pop("scene_id")
    return normalized


def validate_manifest_schema(manifest: Mapping[str, Any], schema: Mapping[str, Any]) -> None:
    errors = sorted(Draft202012Validator(schema).iter_errors(manifest), key=lambda error: list(error.absolute_path))
    if errors:
        error = errors[0]
        path = ".".join(str(part) for part in error.absolute_path) or "root"
        raise DatasetValidationError(f"Manifest schema validation failed at '{path}': {error.message}")


def validate_manifest_semantics(manifest: Mapping[str, Any]) -> None:
    frame_ids: set[str] = set()
    for index, frame in enumerate(manifest["frames"]):
        frame_id = frame["frame_id"]
        if frame["dataset_id"] != manifest["dataset_id"]:
            raise DatasetValidationError(f"Frame {index} ('{frame_id}') dataset_id does not match manifest dataset_id")
        if frame_id in frame_ids:
            raise DatasetValidationError(f"Frame {index} has duplicate frame_id '{frame_id}'")
        frame_ids.add(frame_id)
        expected_frame_id = generate_frame_id(
            frame["dataset_id"], frame["native_id"], frame.get("camera_channel")
        )
        if frame_id != expected_frame_id:
            raise DatasetValidationError(
                f"Frame {index} ('{frame_id}') does not match the Fleet Miner UUID5 identity"
            )
        timestamp = frame.get("timestamp")
        if timestamp is not None and (isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0):
            raise DatasetValidationError(f"Frame {index} ('{frame_id}') timestamp must be an integer >= 0 or null")
    for index, frame in enumerate(manifest["frames"]):
        for relation in ("prev_frame_id", "next_frame_id"):
            related_id = frame.get(relation)
            if related_id is None:
                continue
            if related_id == frame["frame_id"]:
                raise DatasetValidationError(f"Frame {index} ('{frame['frame_id']}') {relation} cannot self-reference")
            if related_id not in frame_ids:
                raise DatasetValidationError(f"Frame {index} ('{frame['frame_id']}') {relation} is not in the manifest")


def validate_manifest(manifest: Mapping[str, Any], schema: Mapping[str, Any]) -> dict[str, Any]:
    normalized = normalize_manifest(manifest)
    validate_manifest_schema(normalized, schema)
    validate_manifest_semantics(normalized)
    return normalized


def validate_profile_manifest_identity(profile: Mapping[str, Any], manifest: Mapping[str, Any]) -> None:
    for field in ("profile_id", "source_type", "dataset_id"):
        if profile[field] != manifest[field]:
            raise DatasetValidationError(
                f"Profile/manifest {field} mismatch: profile='{profile[field]}', manifest='{manifest[field]}'"
            )


def compatibility(manifest: Mapping[str, Any]) -> tuple[str, list[str]]:
    frames = manifest["frames"]
    missing_scene = any(frame.get("scene") is None for frame in frames)
    missing_timestamp = any(frame.get("timestamp") is None for frame in frames)
    if not missing_scene and not missing_timestamp:
        return "FULL", []
    warnings = []
    if missing_scene:
        warnings.append("scene is unavailable for one or more frames")
    if missing_timestamp:
        warnings.append("timestamp is unavailable; temporal filtering will be limited")
    return "CORE", warnings


def resolve_root_uri(root_uri: str) -> Path:
    try:
        root_uri = normalize_user_path_input(root_uri)
    except LocalURIError as exc:
        raise DatasetValidationError(str(exc)) from exc
    match = ENV_PLACEHOLDER.fullmatch(root_uri)
    if root_uri.startswith("${") and match is None:
        raise DatasetValidationError(f"root_uri '{root_uri}' must use an exact ${{ENV_VAR}} placeholder")
    if match:
        value = os.environ.get(match.group(1))
        if not value:
            raise DatasetValidationError(f"Environment variable '{match.group(1)}' required by root_uri is not set")
        root = Path(value)
    else:
        root = Path(root_uri)
    if not root.exists() or not root.is_dir():
        raise DatasetValidationError(f"Resolved root_uri path does not exist: '{root}'")
    return root.resolve()


def check_root_path(root_uri: str) -> Path:
    return resolve_root_uri(root_uri)


def resolve_allowed_path(image_uri: str, dataset_root: Path, artifact_roots: Sequence[Path] = ()) -> Path:
    raw_path = Path(image_uri)
    allowed_roots = (dataset_root.resolve(), *(root.resolve() for root in artifact_roots))
    candidate = (raw_path if raw_path.is_absolute() else dataset_root / raw_path).resolve()
    if not any(candidate.is_relative_to(root) for root in allowed_roots):
        raise DatasetValidationError(f"Image path escapes an allowed root: '{image_uri}'")
    return candidate


def validate_local_image(path: Path) -> None:
    if not path.exists():
        raise DatasetValidationError(f"Image file does not exist: '{path}'")
    if not path.is_file() or not os.access(path, os.R_OK):
        raise DatasetValidationError(f"Image path is not a readable file: '{path}'")
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, UnidentifiedImageError) as error:
        raise DatasetValidationError(f"Corrupt image: '{path}'") from error


def manifest_to_source_frames(manifest: Mapping[str, Any], source_ref: str | None = None) -> tuple[SourceFrame, ...]:
    normalized = normalize_manifest(manifest)
    by_frame_id = {frame["frame_id"]: frame["native_id"] for frame in normalized["frames"]}
    return tuple(
        SourceFrame(
            dataset_id=canonical.dataset_id,
            native_id=canonical.native_id,
            image_uri=canonical.image_uri,
            sample_id=canonical.sample_id,
            scene=canonical.scene,
            timestamp=canonical.timestamp,
            camera_channel=canonical.camera_channel,
            prev_native_id=by_frame_id.get(canonical.prev_frame_id) if canonical.prev_frame_id else None,
            next_native_id=by_frame_id.get(canonical.next_frame_id) if canonical.next_frame_id else None,
            provided_frame_id=canonical.frame_id,
            task_capabilities=canonical.task_capabilities,
            ground_truth_refs=canonical.ground_truth_refs,
            metadata=dict(canonical.metadata),
            source_ref=f"{source_ref}:frames[{index}]" if source_ref else f"frames[{index}]",
        )
        for index, frame in enumerate(normalized["frames"])
        for canonical in (FrameRecord.model_validate(frame),)
    )
