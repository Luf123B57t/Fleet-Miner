"""Backend-owned materialization of a known dataset into immutable memory."""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from fleet_miner.inference.embedding import EmbeddingError, EncoderModelLoadError
from fleet_miner.scoring.memory_manifest import KnownMemoryProvider
from fleet_miner.storage.repositories import DatasetRepository, StorageNotFoundError


logger = logging.getLogger(__name__)
OPENCLIP_CHECKPOINT_LOAD_FAILED = "OPENCLIP_CHECKPOINT_LOAD_FAILED"
OPENCLIP_CHECKPOINT_LOAD_MESSAGE = (
    "Kh\u00f4ng th\u1ec3 t\u1ea3i model embedding OpenCLIP. Checkpoint embedding kh\u00f4ng t\u01b0\u01a1ng th\u00edch ho\u1eb7c b\u1ecb h\u1ecfng. "
    "H\u00e3y ki\u1ec3m tra c\u1ea5u h\u00ecnh runtime."
)


class KnownReferenceError(ValueError):
    pass


class KnownReferenceBuildNotFoundError(LookupError):
    pass


@dataclass(frozen=True, slots=True)
class KnownReferenceSnapshot:
    reference_dataset_id: str
    reference_set_id: str
    reference_set_ref: str
    reference_set_hash: str
    frame_count: int
    encoder_name: str
    encoder_version: str


KnownReferenceBuildState = Literal["PENDING", "RUNNING", "COMPLETED", "FAILED"]
KnownReferenceBuildPhase = Literal[
    "VALIDATING_REFERENCE", "LOADING_EMBEDDING_MODEL", "EMBEDDING", "PERSISTING_REFERENCE", "COMPLETED"
]


@dataclass(frozen=True, slots=True)
class KnownReferenceBuildSnapshot:
    build_id: str
    reference_dataset_id: str
    current_dataset_id: str
    state: KnownReferenceBuildState
    processed_frames: int
    total_frames: int
    current_frame_id: str | None
    result: KnownReferenceSnapshot | None
    error: str | None
    error_code: str | None = None
    phase: KnownReferenceBuildPhase = "LOADING_EMBEDDING_MODEL"
    substage: str | None = None
    phase_processed_frames: int | None = None
    phase_total_frames: int | None = None
    batch_index: int | None = None
    total_batches: int | None = None
    elapsed_seconds: float | None = None
    eta_seconds: float | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.processed_frames <= self.total_frames:
            raise ValueError("Known Reference build progress must be within total_frames")
        if self.total_frames <= 0:
            raise ValueError("Known Reference build requires at least one frame")
        if self.state == "COMPLETED" and (
            self.processed_frames != self.total_frames or self.result is None or self.error is not None
        ):
            raise ValueError("completed Known Reference build must have a complete successful result")
        if self.state == "FAILED" and not self.error:
            raise ValueError("failed Known Reference build must have an error")


@dataclass(slots=True)
class _KnownReferenceBuild:
    build_id: str
    reference_dataset_id: str
    current_dataset_id: str
    frames: tuple
    metadata: object
    state: KnownReferenceBuildState = "PENDING"
    processed_frames: int = 0
    current_frame_id: str | None = None
    result: KnownReferenceSnapshot | None = None
    error: str | None = None
    error_code: str | None = None
    phase: KnownReferenceBuildPhase = "LOADING_EMBEDDING_MODEL"
    substage: str | None = None
    phase_processed_frames: int | None = None
    phase_total_frames: int | None = None
    batch_index: int | None = None
    total_batches: int | None = None
    started_at: float | None = None
    elapsed_seconds: float | None = None
    eta_seconds: float | None = None
    substage_started_at: float | None = None


class KnownReferenceService:
    def __init__(self, *, datasets: DatasetRepository, embedding_service, artifact_root: Path) -> None:
        self._datasets = datasets
        self._embedding_service = embedding_service
        self._artifact_root = artifact_root / "reference_sets"
        self._builds: dict[str, _KnownReferenceBuild] = {}
        self._active_builds: dict[tuple[str, str, str], str] = {}
        self._build_lock = threading.Lock()
        self._worker_lock = threading.Lock()

    def materialize(self, reference_dataset_id: str, current_dataset_id: str) -> KnownReferenceSnapshot:
        frames, metadata = self._prepare(reference_dataset_id, current_dataset_id)
        with self._worker_lock:
            return self._materialize(reference_dataset_id, current_dataset_id, frames, metadata)

    def create_build(self, reference_dataset_id: str, current_dataset_id: str) -> KnownReferenceBuildSnapshot:
        frames, metadata = self._prepare(reference_dataset_id, current_dataset_id)
        key = (reference_dataset_id, current_dataset_id, metadata.config_hash)
        with self._build_lock:
            active_id = self._active_builds.get(key)
            if active_id is not None:
                return self._snapshot_locked(self._builds[active_id])
            build = _KnownReferenceBuild(
                build_id=f"known-ref-build-{uuid.uuid4()}",
                reference_dataset_id=reference_dataset_id,
                current_dataset_id=current_dataset_id,
                frames=frames,
                metadata=metadata,
            )
            self._builds[build.build_id] = build
            self._active_builds[key] = build.build_id
            return self._snapshot_locked(build)

    def get_build(self, reference_dataset_id: str, build_id: str) -> KnownReferenceBuildSnapshot:
        with self._build_lock:
            build = self._builds.get(build_id)
            if build is None or build.reference_dataset_id != reference_dataset_id:
                raise KnownReferenceBuildNotFoundError("Known Reference build was not found")
            return self._snapshot_locked(build)

    def run_build(self, build_id: str) -> None:
        """Run one build at a time so UI requests cannot overload the encoder."""
        with self._worker_lock:
            with self._build_lock:
                build = self._builds.get(build_id)
                if build is None or build.state != "PENDING":
                    return
                build.state = "RUNNING"
                build.started_at = time.monotonic()
            try:
                self._set_phase(
                    build_id, "EMBEDDING", substage="CHECKING_EMBEDDING_CACHE", phase_total_frames=len(build.frames)
                )
                scan_cache = getattr(self._embedding_service, "scan_cache", None)
                if callable(scan_cache):
                    uncached_count = scan_cache(
                        build.frames,
                        lambda processed, total, frame_id, _cached: self._update_phase_progress(
                            build_id, processed, total, frame_id
                        ),
                    )
                else:
                    uncached_count = getattr(self._embedding_service, "uncached_count", lambda _frames: len(build.frames))(build.frames)
                self._set_phase(build_id, "LOADING_EMBEDDING_MODEL")
                if uncached_count > 0:
                    prepare = getattr(self._embedding_service, "prepare", None)
                    if callable(prepare):
                        prepare()
                self._set_phase(
                    build_id, "EMBEDDING", substage="ENCODING_FRAMES", phase_total_frames=uncached_count
                )
                result = self._materialize(
                    build.reference_dataset_id,
                    build.current_dataset_id,
                    build.frames,
                    build.metadata,
                    progress_callback=lambda processed, total, frame_id: self._update_progress(
                        build_id, processed, total, frame_id
                    ),
                    detailed_progress_callback=lambda progress: self._update_detailed_progress(build_id, progress),
                    before_persist=lambda: self._set_phase(
                        build_id, "PERSISTING_REFERENCE", substage="BUILDING_MEMORY_ENTRIES", phase_total_frames=len(build.frames)
                    ),
                    entry_progress_callback=lambda processed, total, frame_id: self._update_phase_progress(
                        build_id, processed, total, frame_id
                    ),
                    before_writing=lambda: self._set_phase(
                        build_id, "PERSISTING_REFERENCE", substage="WRITING_MANIFEST"
                    ),
                    before_validation=lambda: self._set_phase(
                        build_id, "PERSISTING_REFERENCE", substage="VERIFYING_MEMORY_ENTRIES", phase_total_frames=len(build.frames)
                    ),
                    validation_progress_callback=lambda processed, total, frame_id: self._update_phase_progress(
                        build_id, processed, total, frame_id
                    ),
                )
            except EncoderModelLoadError as error:
                logger.exception("known reference OpenCLIP checkpoint load failed", extra=self._encoder_log_context(build))
                self._fail_build(
                    build_id,
                    OPENCLIP_CHECKPOINT_LOAD_MESSAGE,
                    error_code=OPENCLIP_CHECKPOINT_LOAD_FAILED,
                )
            except KnownReferenceError as error:
                self._fail_build(build_id, str(error))
            except Exception:
                logger.exception("known reference build failed", extra=self._encoder_log_context(build))
                self._fail_build(build_id, "Could not create Known Reference.")
            else:
                with self._build_lock:
                    active = self._builds.get(build_id)
                    if active is None:
                        return
                    active.result = result
                    active.processed_frames = len(active.frames)
                    active.state = "COMPLETED"
                    active.phase = "COMPLETED"
                    active.substage = None
                    active.phase_processed_frames = len(active.frames)
                    active.phase_total_frames = len(active.frames)
                    active.elapsed_seconds = self._elapsed(active)
                    active.eta_seconds = 0.0
                    self._active_builds.pop(self._build_key(active), None)

    def _prepare(self, reference_dataset_id: str, current_dataset_id: str):
        if self._datasets.get_dataset(reference_dataset_id) is None:
            raise StorageNotFoundError(f"dataset '{reference_dataset_id}' does not exist")
        if reference_dataset_id == current_dataset_id:
            raise KnownReferenceError("Không thể dùng chính dataset đang mining làm Known Reference. Hãy chọn dữ liệu lịch sử hoặc dữ liệu đã biết khác.")
        frames = tuple(self._datasets.list_frame_records(reference_dataset_id))
        if not frames:
            raise KnownReferenceError("Known Reference phải có ít nhất một frame hợp lệ.")
        if self._embedding_service is None or not hasattr(self._embedding_service, "encode_batch"):
            raise KnownReferenceError("OpenCLIP checkpoint chưa được cấu hình nên chưa thể tạo Known Reference.")
        return frames, self._embedding_service.backend.metadata

    def _materialize(
        self,
        reference_dataset_id: str,
        current_dataset_id: str,
        frames: tuple,
        metadata,
        progress_callback: Callable[[int, int, str], None] | None = None,
        detailed_progress_callback: Callable[[object], None] | None = None,
        before_persist: Callable[[], None] | None = None,
        entry_progress_callback: Callable[[int, int, str], None] | None = None,
        before_writing: Callable[[], None] | None = None,
        before_validation: Callable[[], None] | None = None,
        validation_progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> KnownReferenceSnapshot:
        identity = hashlib.sha256(
            json.dumps(
                [sorted((frame.dataset_id, frame.frame_id, frame.image_uri) for frame in frames), metadata.config_hash],
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        reference_set_id = f"known-{identity[:16]}"
        path = self._artifact_root / f"{reference_set_id}.json"
        try:
            if detailed_progress_callback is not None and hasattr(self._embedding_service, "encode_batch_with_detailed_progress"):
                results = self._embedding_service.encode_batch_with_detailed_progress(frames, detailed_progress_callback)
            elif progress_callback is not None and hasattr(self._embedding_service, "encode_batch_with_progress"):
                results = self._embedding_service.encode_batch_with_progress(frames, progress_callback)
            else:
                results = self._embedding_service.encode_batch(frames)
                if progress_callback is not None:
                    progress_callback(len(frames), len(frames), frames[-1].frame_id)
        except (EmbeddingError, OSError, ValueError) as error:
            raise KnownReferenceError(f"Không thể tạo embedding Known Reference: {error}") from error
        if len(results) != len(frames):
            raise KnownReferenceError("Không thể tạo đủ embedding cho Known Reference.")
        if before_persist is not None:
            before_persist()
        entries = []
        for processed, item in enumerate(results, start=1):
            entries.append({"dataset_id": item.dataset_id, "frame_id": item.frame_id, "vector": list(item.vector)})
            if entry_progress_callback is not None:
                entry_progress_callback(processed, len(results), item.frame_id)
        payload = {
            "schema_version": "known-memory/1",
            "reference_set_id": reference_set_id,
            "reference_set_version": identity,
            "encoder_name": metadata.encoder_name,
            "encoder_version": metadata.encoder_version,
            "encoder_config_hash": metadata.config_hash,
            "embedding_dimension": results[0].dimension,
            "dtype": "float32",
            "normalization": "l2",
            "entries": entries,
        }
        manifest_hash = hashlib.sha256(
            json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        document = {**payload, "manifest_hash": manifest_hash}
        if before_writing is not None:
            before_writing()
        self._artifact_root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, allow_nan=False, sort_keys=True), encoding="utf-8")
        if before_validation is not None:
            before_validation()
        KnownMemoryProvider().resolve(
            str(path), expected_hash=manifest_hash, progress_callback=validation_progress_callback
        )
        return KnownReferenceSnapshot(
            reference_dataset_id,
            reference_set_id,
            str(path),
            manifest_hash,
            len(results),
            metadata.encoder_name,
            metadata.encoder_version,
        )

    def _update_progress(self, build_id: str, processed: int, total: int, frame_id: str) -> None:
        with self._build_lock:
            build = self._builds.get(build_id)
            if (
                build is None
                or build.state != "RUNNING"
                or total != len(build.frames)
                or not 0 <= processed <= total
            ):
                return
            build.processed_frames = processed
            build.current_frame_id = frame_id
            build.phase_processed_frames = processed
            build.phase_total_frames = total

    def _update_detailed_progress(self, build_id: str, progress) -> None:
        with self._build_lock:
            build = self._builds.get(build_id)
            if build is None or build.state != "RUNNING" or progress.total_frames != len(build.frames):
                return
            build.processed_frames = progress.processed_frames
            build.current_frame_id = progress.current_frame_id
            build.batch_index = progress.batch_index
            build.total_batches = progress.total_batches
            build.phase_processed_frames = progress.computed_frames
            build.phase_total_frames = progress.total_compute_frames
            build.elapsed_seconds = self._elapsed(build)
            build.eta_seconds = self._substage_eta(build)

    def _update_phase_progress(self, build_id: str, processed: int, total: int, frame_id: str) -> None:
        with self._build_lock:
            build = self._builds.get(build_id)
            if (
                build is None or build.state != "RUNNING" or build.phase_total_frames != total
                or not 0 <= processed <= total
                or (build.phase_processed_frames is not None and processed < build.phase_processed_frames)
            ):
                return
            build.phase_processed_frames = processed
            build.current_frame_id = frame_id
            build.elapsed_seconds = self._elapsed(build)
            build.eta_seconds = self._substage_eta(build)

    def _set_phase(
        self,
        build_id: str,
        phase: KnownReferenceBuildPhase,
        *,
        substage: str | None = None,
        phase_total_frames: int | None = None,
    ) -> None:
        with self._build_lock:
            build = self._builds.get(build_id)
            if build is not None and build.state == "RUNNING":
                build.phase = phase
                build.substage = substage
                build.phase_processed_frames = 0 if phase_total_frames is not None else None
                build.phase_total_frames = phase_total_frames
                build.current_frame_id = None
                build.batch_index = None
                build.total_batches = None
                build.substage_started_at = time.monotonic()
                build.elapsed_seconds = self._elapsed(build)
                build.eta_seconds = None

    @staticmethod
    def _elapsed(build: _KnownReferenceBuild) -> float | None:
        return None if build.started_at is None else max(0.0, time.monotonic() - build.started_at)

    @staticmethod
    def _substage_eta(build: _KnownReferenceBuild) -> float | None:
        if (
            build.substage_started_at is None or build.phase_processed_frames is None
            or build.phase_total_frames is None or build.phase_processed_frames <= 0
        ):
            return None
        elapsed = max(0.0, time.monotonic() - build.substage_started_at)
        return max(0.0, elapsed * (build.phase_total_frames - build.phase_processed_frames) / build.phase_processed_frames)

    def _fail_build(self, build_id: str, error: str, *, error_code: str | None = None) -> None:
        with self._build_lock:
            build = self._builds.get(build_id)
            if build is None:
                return
            build.error = error or "Could not create Known Reference."
            build.error_code = error_code
            build.elapsed_seconds = self._elapsed(build)
            build.state = "FAILED"
            self._active_builds.pop(self._build_key(build), None)

    @staticmethod
    def _build_key(build: _KnownReferenceBuild) -> tuple[str, str, str]:
        return build.reference_dataset_id, build.current_dataset_id, build.metadata.config_hash

    def _encoder_log_context(self, build: _KnownReferenceBuild) -> dict[str, object]:
        backend = getattr(self._embedding_service, "backend", None)
        checkpoint = getattr(backend, "_checkpoint_ref", None)
        return {
            "build_id": build.build_id,
            "encoder_name": getattr(build.metadata, "encoder_name", None),
            "encoder_config_hash": getattr(build.metadata, "config_hash", None),
            "checkpoint_basename": Path(checkpoint).name if checkpoint else None,
            "device": getattr(backend, "_device", None),
        }

    @staticmethod
    def _snapshot_locked(build: _KnownReferenceBuild) -> KnownReferenceBuildSnapshot:
        return KnownReferenceBuildSnapshot(
            build_id=build.build_id,
            reference_dataset_id=build.reference_dataset_id,
            current_dataset_id=build.current_dataset_id,
            state=build.state,
            processed_frames=build.processed_frames,
            total_frames=len(build.frames),
            current_frame_id=build.current_frame_id,
            result=build.result,
            error=build.error,
            error_code=build.error_code,
            phase=build.phase,
            substage=build.substage,
            phase_processed_frames=build.phase_processed_frames,
            phase_total_frames=build.phase_total_frames,
            batch_index=build.batch_index,
            total_batches=build.total_batches,
            elapsed_seconds=build.elapsed_seconds,
            eta_seconds=build.eta_seconds,
        )
