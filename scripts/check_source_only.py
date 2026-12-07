"""Reject tracked datasets, runtime state and binaries before publishing source.

Checks the Git index (including staged additions), never opens local datasets,
and needs only Python's standard library. Run from any working directory.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 5 * 1024 * 1024
SOURCE_DATA_DIRS = ("src/fleet_miner/data/", "tests/unit/data/", "configs/datasets/")
LOCAL_ROOTS = {
    "data", "dataset", "datasets", "artifacts", "runtime", ".runtime",
    "models", "calibration", "downloads", "uploads", "exports",
    ".venv", "venv", "env", ".ai-log",
}
GENERATED_DIRS = {"node_modules", "__pycache__", ".pytest_cache", ".ruff_cache", ".cache"}
DATA_SUFFIXES = {
    ".csv", ".tsv", ".jsonl", ".parquet", ".arrow", ".feather", ".tfrecord",
    ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".h5", ".hdf5",
    ".npy", ".npz", ".pkl", ".pickle", ".db", ".sqlite", ".sqlite3",
    ".zip", ".tar", ".tgz", ".gz", ".bz2", ".xz", ".7z", ".rar", ".zst",
    ".exe", ".dll", ".bin",
}
MEDIA_SUFFIXES = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff",
    ".mp4", ".avi", ".mov", ".mkv", ".pcd", ".las", ".laz",
}
EXCEPTIONS = {".ai-log/.gitkeep", "tests/fixtures/ai_output_invalid_cases.jsonl"}
LOCAL_OUTPUTS = {"candidate_log.json", "result.json", "result0.json"}


def reasons_for(path: str, size: int) -> list[str]:
    if path in EXCEPTIONS and size <= MAX_FILE_BYTES:
        return []
    parts = PurePosixPath(path).parts
    suffix = PurePosixPath(path).suffix.lower()
    reasons = []
    if parts[0] in LOCAL_ROOTS or any(part in GENERATED_DIRS for part in parts[:-1]):
        reasons.append("local dataset/runtime/dependency directory")
    if any(part in {"data", "datasets"} for part in parts[:-1]) and not path.startswith(SOURCE_DATA_DIRS):
        reasons.append("dataset directory outside the source/test packages")
    if path in LOCAL_OUTPUTS or suffix in DATA_SUFFIXES or ".tfrecord." in path:
        reasons.append("dataset, checkpoint, runtime or build output")
    if suffix in MEDIA_SUFFIXES and not path.startswith("docs/"):
        reasons.append("media payload outside documentation")
    if any(path.endswith(f"{ext}-{sidecar}") for ext in (".db", ".sqlite", ".sqlite3") for sidecar in ("wal", "shm", "journal")):
        reasons.append("database sidecar")
    if parts[-1].startswith(".env") and parts[-1] != ".env.example":
        reasons.append("local environment configuration")
    if size > MAX_FILE_BYTES:
        reasons.append("file exceeds the 5 MiB source-file limit")
    return reasons


def main() -> int:
    # Inspect indexed blobs even when working-tree files have changed or vanished.
    entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=ROOT).split(b"\0")
    tracked = []
    for entry in entries:
        if entry:
            metadata, raw_path = entry.split(b"\t", 1)
            _, oid, _ = metadata.split()
            tracked.append((oid, raw_path.decode("utf-8", errors="surrogateescape")))
    sizes = subprocess.check_output(
        ["git", "cat-file", "--batch-check=%(objectsize)"],
        input=b"".join(oid + b"\n" for oid, _ in tracked), cwd=ROOT,
    ).splitlines()
    violations = []
    for (_, path), raw_size in zip(tracked, sizes, strict=True):
        reasons = reasons_for(path, int(raw_size))
        if reasons:
            violations.append((path, reasons))
    if violations:
        print("Source-only check FAILED:", file=sys.stderr)
        for path, reasons in violations:
            print(f"  {path}: {', '.join(reasons)}", file=sys.stderr)
        print("Keep local files and remove them from Git with git rm --cached -- <path>.", file=sys.stderr)
        return 1
    print(f"Source-only check passed: {len(tracked)} indexed files; no forbidden dataset/runtime paths.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
