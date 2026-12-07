from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from fleet_miner.application.known_reference import KnownReferenceService
from fleet_miner.domain.models import FrameRecord
from fleet_miner.inference.embedding import EmbeddingResult, EncoderMetadata, EncoderModelLoadError


class _Datasets:
    def __init__(self, frame_count: int) -> None:
        self.frames = tuple(
            FrameRecord(dataset_id="reference", frame_id=f"frame-{index}", native_id=f"native-{index}", image_uri=f"frame-{index}.jpg")
            for index in range(frame_count)
        )

    def get_dataset(self, dataset_id: str):
        return object() if dataset_id == "reference" else None

    def list_frame_records(self, dataset_id: str):
        assert dataset_id == "reference"
        return list(self.frames)


class _EmbeddingService:
    def __init__(self, *, fail_at: int | None = None) -> None:
        self.backend = SimpleNamespace(metadata=EncoderMetadata("fake", "v1", "fake-config", expected_dimension=2))
        self.fail_at = fail_at
        self.progress: list[tuple[int, int, str]] = []

    def encode_batch(self, frames):
        return tuple(self._result(frame) for frame in frames)

    def encode_batch_with_progress(self, frames, on_progress):
        results = []
        for index, frame in enumerate(frames, start=1):
            results.append(self._result(frame, index))
            on_progress(index, len(frames), frame.frame_id)
            self.progress.append((index, len(frames), frame.frame_id))
        return tuple(results)

    def _result(self, frame, index: int = 1):
        if self.fail_at == index:
            raise ValueError("fixture embedding failure")
        return EmbeddingResult(frame.dataset_id, frame.frame_id, (1.0, 0.0), self.backend.metadata)


class _DetailedEmbeddingService(_EmbeddingService):
    def scan_cache(self, frames, on_progress):
        for processed, frame in enumerate(frames, start=1):
            on_progress(processed, len(frames), frame.frame_id, 0)
        return len(frames)

    def prepare(self) -> None:
        return None

    def encode_batch_with_detailed_progress(self, frames, on_progress):
        results = tuple(self._result(frame) for frame in frames)
        on_progress(SimpleNamespace(
            processed_frames=len(frames), total_frames=len(frames), current_frame_id=frames[-1].frame_id,
            batch_index=1, total_batches=1, computed_frames=len(frames), total_compute_frames=len(frames),
        ))
        return results


class _FailingPrepareEmbeddingService(_EmbeddingService):
    def __init__(self) -> None:
        super().__init__()
        self.backend = SimpleNamespace(
            metadata=self.backend.metadata,
            _checkpoint_ref="C:/runtime/models/openclip/canonical.pth",
            _device="cpu",
        )

    def prepare(self) -> None:
        raise EncoderModelLoadError("fixture checkpoint failure")


def _service(tmp_path: Path, *, frame_count: int = 4, fail_at: int | None = None):
    embedding = _EmbeddingService(fail_at=fail_at)
    return KnownReferenceService(datasets=_Datasets(frame_count), embedding_service=embedding, artifact_root=tmp_path), embedding


def test_build_reports_real_per_frame_progress_and_preserves_sync_identity(tmp_path: Path) -> None:
    asynchronous, embedding = _service(tmp_path / "async")
    build = asynchronous.create_build("reference", "current")
    assert build.state == "PENDING"
    assert build.phase == "LOADING_EMBEDDING_MODEL"
    assert build.processed_frames == 0
    assert build.total_frames == 4

    asynchronous.run_build(build.build_id)
    completed = asynchronous.get_build("reference", build.build_id)
    synchronous, _ = _service(tmp_path / "sync")
    direct = synchronous.materialize("reference", "current")

    assert embedding.progress == [(1, 4, "frame-0"), (2, 4, "frame-1"), (3, 4, "frame-2"), (4, 4, "frame-3")]
    assert completed.state == "COMPLETED"
    assert completed.phase == "COMPLETED"
    assert completed.processed_frames == completed.total_frames == 4
    assert completed.result is not None
    assert (completed.result.reference_set_id, completed.result.reference_set_hash, completed.result.frame_count) == (direct.reference_set_id, direct.reference_set_hash, direct.frame_count)


def test_build_failure_keeps_completed_frame_count(tmp_path: Path) -> None:
    service, _ = _service(tmp_path, frame_count=5, fail_at=3)
    build = service.create_build("reference", "current")
    service.run_build(build.build_id)

    failed = service.get_build("reference", build.build_id)
    assert failed.state == "FAILED"
    assert failed.processed_frames == 2
    assert failed.total_frames == 5
    assert failed.result is None
    assert failed.error is not None


def test_active_build_is_deduplicated(tmp_path: Path) -> None:
    service, _ = _service(tmp_path)
    first = service.create_build("reference", "current")
    second = service.create_build("reference", "current")

    assert second.build_id == first.build_id


def test_encoder_prepare_failure_is_logged_and_reported_as_a_safe_known_reference_error(tmp_path: Path, caplog) -> None:
    service = KnownReferenceService(
        datasets=_Datasets(1), embedding_service=_FailingPrepareEmbeddingService(), artifact_root=tmp_path
    )
    build = service.create_build("reference", "current")

    service.run_build(build.build_id)
    failed = service.get_build("reference", build.build_id)

    assert failed.state == "FAILED"
    assert failed.processed_frames == 0
    assert failed.error_code == "OPENCLIP_CHECKPOINT_LOAD_FAILED"
    assert failed.error == (
        "Kh\u00f4ng th\u1ec3 t\u1ea3i model embedding OpenCLIP. Checkpoint embedding kh\u00f4ng t\u01b0\u01a1ng th\u00edch ho\u1eb7c b\u1ecb h\u1ecfng. "
        "H\u00e3y ki\u1ec3m tra c\u1ea5u h\u00ecnh runtime."
    )
    record = next(record for record in caplog.records if record.message == "known reference OpenCLIP checkpoint load failed")
    assert record.exc_info is not None
    assert record.build_id == build.build_id
    assert record.checkpoint_basename == "canonical.pth"
    assert record.device == "cpu"


def test_build_resets_frame_progress_for_each_real_reference_substage(tmp_path: Path) -> None:
    datasets = _Datasets(4)
    service = KnownReferenceService(
        datasets=datasets, embedding_service=_DetailedEmbeddingService(), artifact_root=tmp_path
    )
    build = service.create_build("reference", "current")
    observed = []
    original_phase_update = service._update_phase_progress
    original_embedding_update = service._update_detailed_progress

    def capture_phase(*args):
        original_phase_update(*args)
        snapshot = service.get_build("reference", build.build_id)
        observed.append((snapshot.substage, snapshot.phase_processed_frames, snapshot.phase_total_frames))

    def capture_embedding(*args):
        original_embedding_update(*args)
        snapshot = service.get_build("reference", build.build_id)
        observed.append((snapshot.substage, snapshot.phase_processed_frames, snapshot.phase_total_frames))

    service._update_phase_progress = capture_phase  # type: ignore[method-assign]
    service._update_detailed_progress = capture_embedding  # type: ignore[method-assign]
    service.run_build(build.build_id)

    assert ("CHECKING_EMBEDDING_CACHE", 1, 4) in observed
    assert ("ENCODING_FRAMES", 4, 4) in observed
    assert ("BUILDING_MEMORY_ENTRIES", 1, 4) in observed
    assert ("VERIFYING_MEMORY_ENTRIES", 1, 4) in observed
