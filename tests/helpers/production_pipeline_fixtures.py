"""Low-level local artifacts used by production composition tests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from fleet_miner.domain.models import ArtifactReference


def write_npy_artifact(*, path: Path, array: Any, artifact_type: str) -> ArtifactReference:
    """Write an actual checksum-bound NPY artifact for fake neural backends."""
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    value = np.asarray(array)
    np.save(path, value, allow_pickle=False)
    raw_bytes = path.read_bytes()
    return ArtifactReference(
        uri=path.resolve().as_uri(),
        artifact_type=artifact_type,
        format="npy",
        shape=tuple(int(size) for size in value.shape),
        dtype=str(value.dtype),
        checksum=hashlib.sha256(raw_bytes).hexdigest(),
    )
