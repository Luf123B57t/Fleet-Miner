"""Convert an OpenCLIP TorchScript archive to a local state-dict checkpoint."""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _state_dict(value: Any) -> Mapping[str, Any]:
    if hasattr(value, "state_dict") and callable(value.state_dict):
        value = value.state_dict()
    if isinstance(value, Mapping) and isinstance(value.get("state_dict"), Mapping):
        value = value["state_dict"]
    if not isinstance(value, Mapping):
        raise ValueError("input does not contain a state_dict mapping")
    tensors = {str(key): item for key, item in value.items() if str(key) not in {"input_resolution", "context_length", "vocab_size"}}
    if not tensors:
        raise ValueError("state_dict is empty after metadata removal")
    return tensors


def convert(input_path: Path, output_path: Path, *, force: bool = False) -> tuple[list[str], int, str]:
    if not input_path.is_file():
        raise FileNotFoundError(f"input checkpoint does not exist: {input_path}")
    if output_path.exists() and not force:
        raise FileExistsError(f"output exists; pass --force to overwrite: {output_path}")
    import torch

    try:
        loaded = torch.jit.load(str(input_path), map_location="cpu")
    except Exception:
        try:
            try:
                loaded = torch.load(input_path, map_location="cpu", weights_only=True)
            except TypeError:
                loaded = torch.load(input_path, map_location="cpu")
        except Exception as exc:
            raise ValueError(f"unable to load local checkpoint: {input_path}") from exc
    original = loaded.state_dict() if hasattr(loaded, "state_dict") else loaded
    if isinstance(original, Mapping) and isinstance(original.get("state_dict"), Mapping):
        original = original["state_dict"]
    removed = [key for key in ("input_resolution", "context_length", "vocab_size") if isinstance(original, Mapping) and key in original]
    state = dict(_state_dict(loaded))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output_path)
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    return removed, len(state), digest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    removed, key_count, digest = convert(args.input, args.output, force=args.force)
    print(f"input={args.input}")
    print(f"output={args.output}")
    print(f"removed_keys={removed}")
    print(f"state_dict_key_count={key_count}")
    print(f"sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
