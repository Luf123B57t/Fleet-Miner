# ruff: noqa: E402, I001
"""Validate Fleet Miner dataset profiles and canonical manifests offline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fleet_miner.data.errors import DatasetError, DatasetValidationError
from fleet_miner.data.manifest import (
    DEFAULT_SCHEMA_PATH,
    check_root_path,
    compatibility,
    load_json,
    load_schema,
    load_yaml,
    validate_manifest,
    validate_manifest_schema as _validate_manifest_schema,
    validate_manifest_semantics as _validate_manifest_semantics,
    validate_profile,
    validate_profile_manifest_identity,
)
from fleet_miner.data.registry import DatasetAdapterRegistry

# Kept as public imports for the dataset test and script contract.
validate_manifest_schema = _validate_manifest_schema
validate_manifest_semantics = _validate_manifest_semantics


def print_profile_summary(profile: dict[str, Any]) -> None:
    print(f"Dataset profile: {profile['profile_id']}")
    print("Profile: VALID")
    print(f"Source type: {profile['source_type']}")


def print_manifest_summary(manifest: dict[str, Any]) -> None:
    level, warnings = compatibility(manifest)
    print("Manifest: VALID")
    print(f"Frames: {len(manifest['frames'])}")
    print(f"Compatibility: {level}")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"- {warning}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate Fleet Miner dataset profiles and canonical manifests.")
    parser.add_argument("--config", required=True, type=Path, help="Dataset profile YAML path")
    parser.add_argument("--manifest", type=Path, help="Canonical manifest JSON path")
    parser.add_argument("--check-paths", action="store_true", help="Resolve and validate the profile root_uri")
    parser.add_argument("--index", action="store_true", help="Run the configured adapter and deterministic indexer")
    parser.add_argument("--skip-invalid", action="store_true", help="Record invalid source items instead of failing indexing")
    parser.add_argument("--output-manifest", type=Path, help="Write indexed frames as a canonical v2 manifest")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA_PATH, help="Dataset manifest JSON Schema path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        profile = load_yaml(args.config)
        validate_profile(profile)
        root = check_root_path(profile["root_uri"]) if args.check_paths or args.index else None
        print_profile_summary(profile)
        if args.manifest:
            manifest = validate_manifest(load_json(args.manifest), load_schema(args.schema))
            validate_profile_manifest_identity(profile, manifest)
            print_manifest_summary(manifest)
        if args.index:
            if args.output_manifest is None:
                raise DatasetValidationError("--index requires --output-manifest")
            assert root is not None
            result = DatasetAdapterRegistry().index(profile, root, skip_invalid=args.skip_invalid)
            output = {
                "schema_version": "2.0.0",
                "dataset_id": profile["dataset_id"],
                "profile_id": profile["profile_id"],
                "source_type": profile["source_type"],
                "root_uri": profile["root_uri"],
                "frames": [
                    {
                        key: value
                        for key, value in frame.model_dump(mode="json", exclude_none=False).items()
                        if key != "provenance"
                    }
                    for frame in result.frames
                ],
            }
            args.output_manifest.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"Indexed frames: {result.valid_count}")
    except DatasetError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
