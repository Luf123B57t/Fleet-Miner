"""Explicit, proof-gated migration for frozen OpenCLIP normalizer metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fleet_miner.application.production_services import load_frozen_normalizer  # noqa: E402
from fleet_miner.inference.embedding import (  # noqa: E402
    PRODUCTION_ENCODER_NAME,
    openclip_checkpoint_identity,
    openclip_encoder_config_hash,
)


def _legacy_checkpoint_identity(path: Path, historical_basename: str) -> str:
    """Diagnostic-only reproduction of the former filename-sensitive digest."""

    digest = hashlib.sha256()
    digest.update(historical_basename.encode("utf-8"))
    digest.update(path.stat().st_size.to_bytes(8, "big"))
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _legacy_config_hash(checkpoint_identity: str) -> str:
    payload = json.dumps(
        {
            "checkpoint_identity": checkpoint_identity,
            "encoder_name": PRODUCTION_ENCODER_NAME,
            "encoder_version": "v1",
            "model_name": "ViT-B-32",
            "pretrained_tag": "local-checkpoint",
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _atomic_json_write(path: Path, payload: dict[str, object]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="current OpenCLIP checkpoint")
    parser.add_argument("--calibration-dir", required=True)
    parser.add_argument("--proof-checkpoint", help="calibrated OpenCLIP checkpoint with identical bytes")
    parser.add_argument(
        "--legacy-proof-basename",
        help="historical checkpoint basename for diagnostic-only legacy proof",
    )
    parser.add_argument(
        "--legacy-proof-config-hash",
        help="recorded legacy encoder config hash, required with --legacy-proof-basename",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    current = Path(args.checkpoint).expanduser()
    calibration_dir = Path(args.calibration_dir).expanduser()
    current_identity = openclip_checkpoint_identity(current)
    target_hash = openclip_encoder_config_hash(
        encoder_name=PRODUCTION_ENCODER_NAME,
        encoder_version="v1",
        checkpoint_identity=current_identity,
    )
    proof_identity: str | None = None
    proof_kind = "none"
    safe = False
    if args.proof_checkpoint:
        proof_identity = openclip_checkpoint_identity(args.proof_checkpoint)
        safe = proof_identity == current_identity
        proof_kind = "content"
    elif args.legacy_proof_basename or args.legacy_proof_config_hash:
        if not (args.legacy_proof_basename and args.legacy_proof_config_hash):
            parser.error("legacy proof requires both --legacy-proof-basename and --legacy-proof-config-hash")
        proof_identity = _legacy_checkpoint_identity(current, args.legacy_proof_basename)
        safe = _legacy_config_hash(proof_identity) == args.legacy_proof_config_hash
        proof_kind = "legacy-filename-diagnostic"
    else:
        parser.error("--proof-checkpoint or both legacy proof arguments are required")

    print(f"current checkpoint canonical identity: {current_identity}")
    print(f"proof checkpoint identity: {proof_identity}")
    print(f"proof kind: {proof_kind}")
    for name, reference_type in (("rarity.json", "current_pool"), ("novelty.json", "known_memory")):
        path = calibration_dir / name
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            print(f"{name} current encoder_config_hash: {payload.get('encoder_config_hash')}")
            print(f"{name} target encoder_config_hash: {target_hash}")
    print(f"SAFE_TO_MIGRATE = {'YES' if safe else 'NO'}")
    if args.dry_run or not safe:
        return 0 if safe else 2

    for name, reference_type in (("rarity.json", "current_pool"), ("novelty.json", "known_memory")):
        path = calibration_dir / name
        if not path.is_file():
            continue
        backup = path.with_name(f"{path.name}.legacy-backup")
        if backup.exists():
            raise RuntimeError(f"refusing to overwrite existing backup: {backup}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        backup.write_bytes(path.read_bytes())
        payload["encoder_config_hash"] = target_hash
        _atomic_json_write(path, payload)
        profile = load_frozen_normalizer(str(path), reference_type=reference_type)
        if profile.encoder_config_hash != target_hash:
            raise RuntimeError(f"normalizer validation failed after migration: {path}")
        print(f"migrated {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
