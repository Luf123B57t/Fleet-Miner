import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from fleet_miner.domain.models import ArtifactReference
from fleet_miner.scoring.model_risk.segmentation_features import NpyDenseArtifactReader
from fleet_miner.scoring.uncertainty import ModelRiskExecutionError
from fleet_miner.storage.hashing import sha256_file


def _reference(path: str, array: np.ndarray, *, source_path: Path | None = None, checksum: str | None = None, shape: tuple[int, ...] | None = None, dtype: str | None = None, artifact_type: str = "depth-map") -> ArtifactReference:
    data = (source_path or Path(path)).read_bytes()
    return ArtifactReference(
        uri=path,
        artifact_type=artifact_type,
        format="npy",
        shape=array.shape if shape is None else shape,
        dtype=str(array.dtype) if dtype is None else dtype,
        checksum=hashlib.sha256(data).hexdigest() if checksum is None else checksum,
    )


def _ensure_distinct_mtime(path: Path, previous_mtime_ns: int) -> None:
    current = path.stat()
    target_mtime_ns = max(current.st_mtime_ns, previous_mtime_ns) + 1_000_000_000
    os.utime(path, ns=(current.st_atime_ns, target_mtime_ns))
    assert path.stat().st_mtime_ns != previous_mtime_ns


def test_reader_accepts_native_local_and_file_uri(tmp_path: Path) -> None:
    array = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    path = tmp_path / "depth.npy"
    np.save(path, array, allow_pickle=False)
    reader = NpyDenseArtifactReader()

    native = reader.read(_reference(str(path), array))
    file_uri = reader.read(_reference(path.as_uri(), array, source_path=path))
    assert native == file_uri
    assert native.shape == array.shape
    assert native.values == tuple(float(value) for value in array.reshape(-1))

    native_array = reader.read_numpy(_reference(str(path), array))
    np.testing.assert_array_equal(native_array, array)
    assert native_array.flags.writeable is False


def test_streaming_file_checksum_matches_exact_file_bytes(tmp_path: Path) -> None:
    path = tmp_path / "payload.npy"
    path.write_bytes(b"dense-artifact-checksum")
    assert sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_reader_supports_segmentation_dense_artifacts(tmp_path: Path) -> None:
    array = np.asarray([[0, 1], [2, 3]], dtype=np.int64)
    path = tmp_path / "mask.npy"
    np.save(path, array, allow_pickle=False)
    reference = _reference(str(path), array, artifact_type="segmentation-mask")
    assert NpyDenseArtifactReader().read(reference).shape == (2, 2)


def test_reader_windows_native_uri_uses_shared_resolver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    array = np.asarray([[0.25]], dtype=np.float32)
    path = tmp_path / "depth.npy"
    np.save(path, array, allow_pickle=False)
    seen: list[str] = []

    def resolve(uri: str) -> Path:
        seen.append(uri)
        return path

    import fleet_miner.scoring.model_risk.segmentation_features as module

    monkeypatch.setattr(module, "local_path_from_uri", resolve)
    windows_uri = r"F:\PAST\VinUni\BUILD_PHASE\P-221\artifact.npy"
    result = NpyDenseArtifactReader().read(_reference(str(path), array))
    assert result.shape == (1, 1)
    assert seen == [str(path)]

    # The reader receives the native Windows form in production; the patched
    # resolver lets this Linux-hosted test exercise that exact boundary.
    reference = _reference(str(path), array)
    reference.uri = windows_uri
    assert NpyDenseArtifactReader().read(reference).values == (0.25,)
    assert seen[-1] == windows_uri


def test_reader_preserves_integrity_and_contract_checks(tmp_path: Path) -> None:
    array = np.asarray([[1.0, 2.0]], dtype=np.float32)
    path = tmp_path / "depth.npy"
    np.save(path, array, allow_pickle=False)
    reader = NpyDenseArtifactReader()

    with pytest.raises(ModelRiskExecutionError, match="checksum mismatch"):
        reader.read(_reference(str(path), array, checksum="0" * 64))
    with pytest.raises(ModelRiskExecutionError, match="shape mismatch"):
        reader.read(_reference(str(path), array, shape=(2, 1)))
    with pytest.raises(ModelRiskExecutionError, match="dtype mismatch"):
        reader.read(_reference(str(path), array, dtype="float64"))


def test_reader_reuses_verified_file_and_revalidates_changed_file_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    array = np.asarray([[1.0, 2.0]], dtype=np.float32)
    path = tmp_path / "depth.npy"
    np.save(path, array, allow_pickle=False)
    reference = _reference(str(path), array)
    calls = 0

    import fleet_miner.scoring.model_risk.segmentation_features as module

    original = module.sha256_file

    def counted(target: Path) -> str:
        nonlocal calls
        calls += 1
        return original(target)

    monkeypatch.setattr(module, "sha256_file", counted)
    reader = NpyDenseArtifactReader()
    reader.read_numpy(reference)
    reader.read_numpy(reference)
    assert calls == 1

    original_mtime_ns = path.stat().st_mtime_ns
    np.save(path, np.asarray([[3.0, 4.0]], dtype=np.float32), allow_pickle=False)
    # Production artifacts are immutable; this artificial replacement must change cache-key metadata.
    _ensure_distinct_mtime(path, original_mtime_ns)
    with pytest.raises(ModelRiskExecutionError, match="checksum mismatch"):
        reader.read_numpy(reference)
    assert calls == 2


@pytest.mark.parametrize("uri", ["https://example.com/a.npy", "s3://bucket/a.npy"])
def test_reader_rejects_remote_artifacts(uri: str) -> None:
    reference = ArtifactReference(uri=uri, artifact_type="depth-map", format="npy")
    with pytest.raises(ModelRiskExecutionError, match="dense artifact URI must be local"):
        NpyDenseArtifactReader().read(reference)
