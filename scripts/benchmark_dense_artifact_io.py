"""Checkpointed retained-style versus streaming dense NPY artifact I/O benchmark."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from fleet_miner.application.model_factory import _DenseArtifactStore  # noqa: E402
from fleet_miner.domain.models import ArtifactReference  # noqa: E402
from fleet_miner.scoring.model_risk.segmentation_features import NpyDenseArtifactReader  # noqa: E402

OUTPUT = ROOT / "runtime" / "benchmarks" / "dense_artifact_io.json"
WORK_ROOT = ROOT / "runtime" / "benchmarks" / "dense_artifact_io_work"
WORKLOADS = {
    "segmentation_logits_720p": (3, 720, 1280),
    "segmentation_mask_1080p": (1080, 1920),
    "depth_map_1080p": (1080, 1920),
    "depth_tta_720p_x4": (4, 720, 1280),
}


def save(payload: dict) -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, OUTPUT)


def measure(action):
    tracemalloc.start()
    started = time.perf_counter()
    result = action()
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, {"sec": elapsed, "tracemalloc_peak_mb": peak / 1024**2}


def retained_write(path: Path, array: np.ndarray):
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(b"\0")
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
    digest.update(b"\0")
    digest.update(array.tobytes(order="C"))
    np.save(path, array, allow_pickle=False)
    return digest.hexdigest(), hashlib.sha256(path.read_bytes()).hexdigest()


def retained_read(reference: ArtifactReference):
    path = Path(reference.uri)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != reference.checksum:
        raise RuntimeError("retained checksum mismatch")
    return np.load(path, allow_pickle=False)


def workload_array(name: str, shape: tuple[int, ...]) -> np.ndarray:
    randomizer = np.random.default_rng(sum(map(ord, name)))
    if "mask" in name:
        return randomizer.integers(0, 19, size=shape, dtype=np.int64)
    return randomizer.random(shape, dtype=np.float32)


def main() -> None:
    result = {"status": "running", "workloads": {}}
    save(result)
    for name, shape in WORKLOADS.items():
        array = workload_array(name, shape)
        retained_path = WORK_ROOT / f"retained-{name}.npy"
        retained_path.parent.mkdir(parents=True, exist_ok=True)
        (retained_name, retained_checksum), before_write = measure(lambda: retained_write(retained_path, array))
        reference = ArtifactReference(uri=str(retained_path), artifact_type=name, format="npy", shape=array.shape, dtype=str(array.dtype), checksum=retained_checksum)
        retained_array, before_read = measure(lambda: retained_read(reference))
        store = _DenseArtifactStore(WORK_ROOT / "optimized")
        optimized_reference, after_write = measure(lambda: store.write(None, array, artifact_type=name))
        reader = NpyDenseArtifactReader()
        optimized_array, after_read = measure(lambda: reader.read_numpy(optimized_reference))
        _, repeated_before = measure(lambda: tuple(retained_read(reference) for _ in range(4)))
        _, repeated_after = measure(lambda: tuple(reader.read_numpy(optimized_reference) for _ in range(4)))
        result["workloads"][name] = {
            "shape": list(array.shape), "dtype": str(array.dtype), "file_bytes": retained_path.stat().st_size,
            "array_digest": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
            "before": {"write": before_write, "read_verify": before_read, "repeated_read": repeated_before},
            "after": {"write": after_write, "read_verify": after_read, "repeated_read": repeated_after},
            "parity": {
                "NPY_FILE_BYTES_EQUAL": retained_path.read_bytes() == Path(optimized_reference.uri).read_bytes(),
                "ARTIFACT_FILENAME_EQUAL": Path(optimized_reference.uri).name == f"{retained_name}-{name}.npy",
                "CHECKSUM_EQUAL": retained_checksum == optimized_reference.checksum,
                "ARRAY_VALUES_EQUAL": np.array_equal(retained_array, optimized_array),
                "DTYPE_EQUAL": retained_array.dtype == optimized_array.dtype,
                "SHAPE_EQUAL": retained_array.shape == optimized_array.shape,
                "READ_ONLY": not optimized_array.flags.writeable,
            },
        }
        save(result)
    result["status"] = "completed"
    save(result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
