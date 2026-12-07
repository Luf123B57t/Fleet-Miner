"""Single production composition of the seven orchestration stages."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from fleet_miner.application.orchestrator import (
    CanonicalPersistenceStage,
    OrchestrationStage,
    PipelineContext,
    PipelineExecutionError,
)
from fleet_miner.domain.enums import QualityStatus, SelectionStrategy
from fleet_miner.domain.models import FrameRecord
from fleet_miner.inference.detector import _local_image_loader
from fleet_miner.inference.embedding import EmbeddingExtractor
from fleet_miner.inference.quality import QualityChecker
from fleet_miner.scoring.memory_manifest import KnownMemoryProvider
from fleet_miner.scoring.model_risk.pre_nms import (
    ArtifactPreNMSProvider,
    PreNMSArtifact,
    PreNMSArtifactStore,
    PreNMSConfig,
    associate_pre_nms_counts,
)


@dataclass(slots=True)
class ProductionPipelineStages:
    """Thin stage coordinator; algorithms remain injected at their boundaries."""

    datasets: Any
    quality_checker: QualityChecker
    embedding_extractor: EmbeddingExtractor | None
    persistence: CanonicalPersistenceStage
    partitions: Any | None = None
    pre_nms_store: PreNMSArtifactStore | None = None
    pre_nms_config: PreNMSConfig = PreNMSConfig()
    scoring_fn: Callable[[PipelineContext, Sequence[FrameRecord], Mapping[OrchestrationStage, object], object | None], object] | None = None
    selection_fn: Callable[[PipelineContext, object], object] | None = None
    known_memory_provider: KnownMemoryProvider | None = None

    def index(self, context: PipelineContext) -> dict[str, object]:
        frames = tuple(self.datasets.list_frame_records(context.command.dataset_id))
        if context.command.partition_id:
            if self.partitions is None:
                raise PipelineExecutionError("DatasetPartition persistence is unavailable")
            partition = self.partitions.get(context.command.partition_id)
            if partition is None or partition.current_dataset_id != context.command.dataset_id:
                raise PipelineExecutionError("DatasetPartition is unavailable for run dataset")
            available = {frame.frame_id: frame for frame in frames}
            try:
                frames = tuple(available[frame_id] for frame_id in partition.unlabeled_frame_ids)
            except KeyError as error:
                raise PipelineExecutionError("DatasetPartition references an unavailable U frame") from error
        elif context.command.calibration_split_id:
            split = self.datasets.get_calibration_split(context.command.calibration_split_id)
            if split is None or split["dataset_id"] != context.command.dataset_id:
                raise ValueError("calibration split is unavailable for run dataset")
            calibration_ids = set(split["calibration_frame_ids"])
            mining_ids = set(split["mining_frame_ids"])
            if calibration_ids.intersection(mining_ids):
                raise ValueError("calibration/mining split overlap")
            frames = tuple(frame for frame in frames if frame.frame_id in mining_ids)
        if context.progress is not None:
            context.progress.start(total_units=len(frames), unit_type="dataset_frames_resolved")
        frames = self._resolve_dataset_relative_images(frames, progress=context.progress)
        if context.progress is not None:
            context.progress.complete()
        return {"frames": frames, "total_frames": len(frames), "processed_frames": 0}

    def _resolve_dataset_relative_images(
        self, frames: Sequence[FrameRecord], *, progress=None
    ) -> tuple[FrameRecord, ...]:
        """Make indexed relative image URIs readable by local inference.

        nuScenes records intentionally preserve paths such as ``samples/...``
        relative to their dataset root.  Pipeline workers, quality checks and
        detector adapters run from the application root, so they require an
        absolute backend-visible path.  Frame IDs and every other canonical
        field remain untouched.
        """
        resolved: list[FrameRecord] = []
        roots: dict[str, Path] = {}
        for completed_units, frame in enumerate(frames, start=1):
            if progress is not None:
                progress.begin_frame(
                    index=completed_units, total=len(frames), frame_id=frame.frame_id,
                    substage="ingestion_resolve_path", activity="ingestion_resolve_path",
                )
            configured = Path(frame.image_uri).expanduser()
            if configured.is_absolute():
                resolved.append(frame)
                if progress is not None:
                    progress.advance(completed_units, current_frame_id=frame.frame_id)
                continue
            root = roots.get(frame.dataset_id)
            if root is None:
                dataset = self.datasets.get_dataset(frame.dataset_id)
                if dataset is None:
                    raise ValueError(f"dataset '{frame.dataset_id}' is unavailable")
                root = Path(str(dataset["source_uri"])).expanduser().resolve()
                roots[frame.dataset_id] = root
            image_path = (root / configured).resolve()
            try:
                image_path.relative_to(root)
            except ValueError as error:
                raise ValueError(f"frame '{frame.frame_id}' image escapes dataset root") from error
            resolved.append(frame.model_copy(update={"image_uri": str(image_path)}))
            if progress is not None:
                progress.advance(completed_units, current_frame_id=frame.frame_id)
        return tuple(resolved)

    def quality(self, context: PipelineContext) -> dict[str, object]:
        frames = self._frames(context)
        base = self.quality_checker.config
        run_quality = replace(
            base,
            blur_threshold=base.blur_threshold if context.command.quality.blur_threshold is None else context.command.quality.blur_threshold,
            min_brightness=base.min_brightness if context.command.quality.min_brightness is None else context.command.quality.min_brightness,
            max_brightness=base.max_brightness if context.command.quality.max_brightness is None else context.command.quality.max_brightness,
        )
        checker = QualityChecker(run_quality)
        quality: dict[str, object] = {}
        if context.progress is not None:
            context.progress.start(total_units=len(frames), unit_type="u_images_attempted")
        for completed_units, frame in enumerate(frames, start=1):
            if context.progress is not None:
                context.progress.begin_frame(
                    index=completed_units, total=len(frames), frame_id=frame.frame_id,
                    substage="quality_check", activity="quality_check",
                )
            try:
                quality[frame.frame_id] = checker.check(_local_image_loader(frame))
            except Exception as exc:
                if context.command.quality.skip_unreadable:
                    if context.progress is not None:
                        context.progress.advance(completed_units, current_frame_id=frame.frame_id)
                    continue
                raise PipelineExecutionError(f"quality failed for frame '{frame.frame_id}': {exc}") from exc
            if context.progress is not None:
                context.progress.advance(completed_units, current_frame_id=frame.frame_id)
        eligible_ids = tuple(
            frame.frame_id for frame in frames
            if getattr(quality.get(frame.frame_id), "status", None) is QualityStatus.PASS
        )
        eligible_set = set(eligible_ids)
        rejected_ids = tuple(frame.frame_id for frame in frames if frame.frame_id not in eligible_set)
        if context.progress is not None:
            context.progress.complete()
        return {
            "quality": quality,
            "eligible_frame_ids": eligible_ids,
            "rejected_frame_ids": rejected_ids,
            "processed_frames": len(quality),
            "total_frames": len(frames),
        }

    def perception(self, context: PipelineContext) -> dict[str, object]:
        if context.perception is None:
            raise PipelineExecutionError("PERCEPTION requires a resolved perception adapter")
        frames = self._eligible_frames(context)
        predictions: dict[str, object] = {}
        pre_nms_refs: dict[str, str] = {}
        if context.progress is not None:
            context.progress.start(total_units=len(frames), unit_type="quality_eligible_u_frames_predicted")
        batch_size = context.command.model.batch_size
        for start in range(0, len(frames), batch_size):
            batch = tuple(frames[start:start + batch_size])
            for index, frame in enumerate(batch, start=start + 1):
                if context.progress is not None:
                    context.progress.begin_frame(
                        index=index, total=len(frames), frame_id=frame.frame_id,
                        substage=f"perception_{context.command.model.perception_task.value}",
                        activity="perception_predict",
                    )
            predict_batch = getattr(context.perception, "predict_batch", None)
            outputs = tuple(predict_batch(batch)) if callable(predict_batch) else tuple(
                context.perception.predict(frame) for frame in batch
            )
            if len(outputs) != len(batch):
                raise PipelineExecutionError("PERCEPTION batch output count does not match eligible frames")
            proposals_for = getattr(context.perception, "pre_nms_proposals_for", None)
            for index, (frame, prediction) in enumerate(zip(batch, outputs, strict=True), start=start + 1):
                predictions[frame.frame_id] = prediction
                proposals = proposals_for(frame) if callable(proposals_for) else getattr(context.perception, "last_pre_nms_proposals", ())
                self._persist_pre_nms(context, frame, prediction, proposals, pre_nms_refs)
                if context.progress is not None:
                    context.progress.advance(index, current_frame_id=frame.frame_id)
        if context.progress is not None:
            context.progress.complete()
        return {"predictions": predictions, "frames": frames, "pre_nms_refs": pre_nms_refs}

    def _persist_pre_nms(self, context, frame, prediction, proposals, references: dict[str, str]) -> None:
        if self.pre_nms_store is None or not proposals or not hasattr(prediction, "instances"):
            return
        counts = associate_pre_nms_counts(proposals, [item.bbox for item in prediction.instances], self.pre_nms_config)
        entries = {
            item.prediction_id: count
            for item, count in zip(prediction.instances, counts, strict=True)
            if item.prediction_id is not None
        }
        payload = {
            "schema_version": "fleet-miner/pre-nms/1",
            "run_id": context.run_id,
            "dataset_id": frame.dataset_id,
            "frame_id": frame.frame_id,
            "model_identity_hash": hashlib.sha256(
                f"{context.command.model.model_family}:{context.command.model.model_id}:{context.command.model.model_version}".encode()
            ).hexdigest(),
            "matching_config": {
                "pre_nms_score_threshold": self.pre_nms_config.pre_nms_score_threshold,
                "pre_nms_max_boxes": self.pre_nms_config.pre_nms_max_boxes,
                "tau_match": self.pre_nms_config.tau_match,
            },
            "entries": entries,
            "raw_proposal_digest": hashlib.sha256(
                json.dumps(proposals, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            ).hexdigest(),
        }
        checksum = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()
        references[frame.frame_id] = self.pre_nms_store.write(PreNMSArtifact(**payload, checksum=checksum))

    def embedding(self, context: PipelineContext) -> dict[str, object]:
        if self.embedding_extractor is None:
            raise PipelineExecutionError("production embedding encoder is not configured")
        frames = self._eligible_frames(context)
        if context.progress is not None:
            context.progress.start(total_units=len(frames), unit_type="quality_eligible_u_frames_encoded")
            context.progress.set_substage("embedding_encoding")
        if context.progress is not None and hasattr(self.embedding_extractor, "encode_batch_with_detailed_progress"):
            embeddings = self.embedding_extractor.encode_batch_with_detailed_progress(
                frames,
                lambda progress: context.progress.advance(
                    progress.processed_frames, current_frame_id=progress.current_frame_id
                ),
                on_batch_start=lambda progress: context.progress.begin_frame_batch(
                    start_index=progress.batch_start_index or 1,
                    end_index=progress.batch_end_index or 1,
                    total=progress.total_frames,
                    batch_index=progress.batch_index,
                    total_batches=progress.total_batches,
                    substage="embedding_encoding",
                    activity="embedding_encode_batch",
                ),
            )
        else:
            embeddings = self.embedding_extractor.encode_batch(frames)
        expected = tuple(frame.frame_id for frame in frames)
        actual = tuple(item.frame_id for item in embeddings)
        if len(set(actual)) != len(actual) or actual != expected:
            raise PipelineExecutionError("EMBEDDING output frame ids do not match eligible frames")
        if context.progress is not None:
            context.progress.complete()
        return {"embeddings": {item.frame_id: item for item in embeddings}}

    def scoring(self, context: PipelineContext) -> object:
        if context.perception is None:
            raise PipelineExecutionError("SCORING requires a resolved perception adapter")
        if self.scoring_fn is None:
            raise PipelineExecutionError("production scoring services are not configured")
        known_memory = None
        if context.command.reference_set_ref:
            if self.known_memory_provider is None:
                raise PipelineExecutionError("Known Memory provider is not configured")
            known_memory = self.known_memory_provider.resolve(
                context.command.reference_set_ref,
                expected_hash=context.command.reference_set_hash,
            )
        completed = dict(context.completed)
        if context.progress is not None:
            context.progress.start(
                total_units=len(self._eligible_frames(context)),
                unit_type="quality_eligible_u_frames_scored",
            )
        perception = completed.get(OrchestrationStage.PERCEPTION)
        if self.pre_nms_store is not None and isinstance(perception, Mapping):
            refs = perception.get("pre_nms_refs")
            if isinstance(refs, Mapping) and refs:
                completed[OrchestrationStage.PERCEPTION] = {
                    **perception,
                    "pre_nms_provider": ArtifactPreNMSProvider(self.pre_nms_store, refs),
                }
        scoring_context = context
        if completed != context.completed:
            scoring_context = replace(context, completed=completed)
        return self.scoring_fn(scoring_context, self._eligible_frames(context), completed, known_memory)

    def selection(self, context: PipelineContext) -> object:
        if self.selection_fn is None:
            raise PipelineExecutionError("production selection services are not configured")
        scoring = context.completed.get(OrchestrationStage.SCORING)
        if context.progress is not None:
            context.progress.start(
                total_units=2 if context.command.selection.strategy is SelectionStrategy.RANDOM else 5,
                unit_type="selection_steps",
            )
        result = self.selection_fn(context, scoring)
        if context.progress is not None:
            context.progress.complete()
        return result

    def persist(self, context: PipelineContext) -> object:
        return self.persistence.persist(context)

    @staticmethod
    def _frames(context: PipelineContext) -> tuple[FrameRecord, ...]:
        indexed = context.completed.get(OrchestrationStage.INGESTION)
        if not isinstance(indexed, Mapping) or not isinstance(indexed.get("frames"), Sequence):
            raise PipelineExecutionError("INGESTION did not provide canonical frames")
        frames = tuple(indexed["frames"])
        if any(not isinstance(frame, FrameRecord) for frame in frames):
            raise PipelineExecutionError("INGESTION contains a non-canonical frame")
        return frames

    @classmethod
    def _eligible_frames(cls, context: PipelineContext) -> tuple[FrameRecord, ...]:
        frames = cls._frames(context)
        quality = context.completed.get(OrchestrationStage.QUALITY)
        if not isinstance(quality, Mapping) or not isinstance(quality.get("eligible_frame_ids"), Sequence):
            raise PipelineExecutionError("QUALITY did not provide eligible_frame_ids")
        eligible_ids = tuple(quality["eligible_frame_ids"])
        known_ids = {frame.frame_id for frame in frames}
        if any(not isinstance(frame_id, str) or frame_id not in known_ids for frame_id in eligible_ids):
            raise PipelineExecutionError("QUALITY eligible_frame_ids reference unknown frames")
        eligible_set = set(eligible_ids)
        return tuple(frame for frame in frames if frame.frame_id in eligible_set)
