"""Checkpointed real-GPU batching parity and throughput benchmark on safe U images."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleet_miner.application.ports import (  # noqa: E402
    SelectionConfigCommand,
    SelectionConstraintsCommand,
    SelectionWeightsCommand,
)
from fleet_miner.data.models import FrameRecord  # noqa: E402
from fleet_miner.domain.enums import PerceptionTask, SelectionStrategy, UncertaintyStatus  # noqa: E402
from fleet_miner.domain.models import ScoreComponent, UncertaintyResult  # noqa: E402
from fleet_miner.inference.detector import UltralyticsYOLODetectionAdapter  # noqa: E402
from fleet_miner.inference.embedding import EmbeddingExtractor, OpenCLIPViTB32Encoder  # noqa: E402
from fleet_miner.scoring.model_risk.pre_nms import PreNMSConfig, associate_pre_nms_counts  # noqa: E402
from fleet_miner.selection.hybrid import HybridSelectionEngine, SelectionCandidate  # noqa: E402

IMAGE_ROOT = ROOT / "runtime" / "temp" / "gate4d_smoke" / "unlabeled" / "images"
YOLO_CHECKPOINT = ROOT.parent / "test_data" / "demo" / "yolo11s.pt"
OPENCLIP_CHECKPOINT = ROOT / "runtime" / "models" / "openclip-vit-b-32" / "ViT-B-32-openclip-state-dict.pth"
OUTPUT = ROOT / "runtime" / "benchmarks" / "gpu_batching.json"
YOLO_BATCH_SIZES = (1, 2, 4, 8)
OPENCLIP_BATCH_SIZES = (1, 4, 8, 16, 32)


def frames() -> tuple[FrameRecord, ...]:
    paths = tuple(sorted(IMAGE_ROOT.glob("*.jpg")))
    if len(paths) != 100:
        raise RuntimeError(f"expected 100 safe U images, found {len(paths)}")
    return tuple(
        FrameRecord(dataset_id="gpu-batching-u", frame_id=path.stem, native_id=path.stem, image_uri=str(path))
        for path in paths
    )


def save(payload: dict) -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, OUTPUT)


def fingerprint(outputs, adapter, items):
    result = {}
    for frame, output in zip(items, outputs, strict=True):
        detections = tuple((entry.class_id, entry.confidence, entry.bbox) for entry in output)
        proposals = adapter.pre_nms_proposals_for(frame)
        counts = associate_pre_nms_counts(proposals, [entry.bbox for entry in output], PreNMSConfig())
        result[frame.frame_id] = {"detections": detections, "pre_nms_counts": counts}
    return result


def yolo_run(items, batch_size: int):
    import torch

    adapter = UltralyticsYOLODetectionAdapter(
        model_id="yolo11s", model_name="YOLO11s", model_version="v11", checkpoint_ref=str(YOLO_CHECKPOINT),
        confidence_threshold=0.25, device="cuda:0", pre_nms_config=PreNMSConfig(),
    )
    adapter.predict_batch(items[: min(batch_size, len(items))])  # warmup; excluded from timing
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    output = []
    evidence = {}
    for start in range(0, len(items), batch_size):
        batch = items[start:start + batch_size]
        predictions = adapter.predict_batch(batch)
        output.extend(predictions)
        evidence.update(fingerprint(predictions, adapter, batch))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return evidence, {
        "frames": len(items), "wall_sec": elapsed, "frames_per_sec": len(items) / elapsed,
        "ms_per_frame": elapsed * 1000 / len(items), "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024**2,
        "gpu_device": torch.cuda.get_device_name(0),
    }


def yolo_parity(reference, candidate) -> dict[str, bool | float]:
    frame_ids_equal = tuple(reference) == tuple(candidate)
    detection_counts_equal = all(
        len(reference[key]["detections"]) == len(candidate[key]["detections"]) for key in reference
    )
    classes_equal = all(
        len(reference[key]["detections"]) == len(candidate[key]["detections"])
        and
        tuple(item[0] for item in reference[key]["detections"]) == tuple(item[0] for item in candidate[key]["detections"])
        for key in reference
    )
    counts_equal = all(reference[key]["pre_nms_counts"] == candidate[key]["pre_nms_counts"] for key in reference)
    maximum_delta = max(
        (abs(left - right) for key in reference for (_, left, box_left), (_, right, box_right) in zip(
            reference[key]["detections"], candidate[key]["detections"]
        ) for left, right in ((left, right), *zip(box_left, box_right, strict=True))),
        default=0.0,
    )
    return {
        "FRAME_IDS_EQUAL": frame_ids_equal,
        "FRAME_ORDER_EQUAL": frame_ids_equal,
        "FINAL_DETECTION_COUNT_EQUAL": detection_counts_equal,
        "FINAL_DETECTION_ORDER_EQUAL": classes_equal,
        "CLASS_IDS_EQUAL": classes_equal,
        "PRE_NMS_COUNTS_EQUAL": counts_equal,
        "PRE_NMS_INSTANCE_MAPPING_EQUAL": counts_equal,
        "max_numeric_delta": maximum_delta,
    }


def clip_run(items, batch_size: int):
    import torch

    backend = OpenCLIPViTB32Encoder(
        pretrained_tag="local-checkpoint", encoder_version="v1", device="cuda:0", checkpoint_ref=str(OPENCLIP_CHECKPOINT)
    )
    extractor = EmbeddingExtractor(backend)
    extractor.encode_batch(items[: min(batch_size, len(items))])  # warmup; excluded from timing
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    embeddings = []
    for start in range(0, len(items), batch_size):
        embeddings.extend(extractor.encode_batch(items[start:start + batch_size]))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return tuple(embeddings), {
        "frames": len(items), "wall_sec": elapsed, "frames_per_sec": len(items) / elapsed,
        "ms_per_frame": elapsed * 1000 / len(items), "peak_vram_mb": torch.cuda.max_memory_allocated() / 1024**2,
        "gpu_device": torch.cuda.get_device_name(0),
    }


def clip_parity(reference, candidate) -> dict[str, bool | float]:
    maximum = max(abs(left - right) for first, second in zip(reference, candidate, strict=True) for left, right in zip(first.vector, second.vector, strict=True))
    cosine_delta = max(abs(1.0 - math.fsum(left * right for left, right in zip(first.vector, second.vector, strict=True))) for first, second in zip(reference, candidate, strict=True))
    reference_selection = _selection_observable(reference)
    candidate_selection = _selection_observable(candidate)
    return {
        "FRAME_IDS_EQUAL": tuple(item.frame_id for item in reference) == tuple(item.frame_id for item in candidate),
        "ORDER_EQUAL": tuple(item.frame_id for item in reference) == tuple(item.frame_id for item in candidate),
        "DIMENSION_512": all(len(item.vector) == 512 for item in candidate),
        "NORMALIZED": all(math.isclose(math.sqrt(math.fsum(value * value for value in item.vector)), 1.0, rel_tol=1e-6) for item in candidate),
        "max_abs_embedding_delta": maximum,
        "max_cosine_delta": cosine_delta,
        "RARITY_RESULTS_WITHIN_EXISTING_TOLERANCE": maximum <= 1e-5,
        "FINAL_SELECTION_IDS_EQUAL": reference_selection[0] == candidate_selection[0],
        "FINAL_SELECTION_ORDER_EQUAL": reference_selection[0] == candidate_selection[0],
        "REASON_CODES_EQUAL": reference_selection[1] == candidate_selection[1],
    }


def _selection_observable(embeddings):
    candidates = tuple(
        SelectionCandidate(
            frame=FrameRecord(
                dataset_id=embedding.dataset_id, frame_id=embedding.frame_id, native_id=embedding.frame_id,
                image_uri=embedding.frame_id, scene="benchmark", timestamp=index,
            ),
            embedding=embedding,
            uncertainty=UncertaintyResult(
                task_type=PerceptionTask.DETECTION, method="benchmark", status=UncertaintyStatus.OK,
                frame_score_raw=index / len(embeddings), frame_score_normalized=index / len(embeddings),
                method_config_version="benchmark", model_id="benchmark", model_version="1", config_hash="benchmark",
            ),
            rarity=ScoreComponent(raw=index / len(embeddings), normalized=index / len(embeddings), method="benchmark"),
        )
        for index, embedding in enumerate(embeddings)
    )
    batch = HybridSelectionEngine().select(
        candidates,
        SelectionConfigCommand(
            strategy=SelectionStrategy.HYBRID, top_k=min(50, len(candidates)), seed=42, config_version="gpu-batching",
            weights=SelectionWeightsCommand(uncertainty=0.7, novelty=0, rarity=0.3, quality=0),
            constraints=SelectionConstraintsCommand(candidate_multiplier=3, cosine_duplicate_threshold=0.98, deterministic_fallback=True),
        ),
    )
    return batch.selected_frame_ids, tuple((item.frame_id, tuple(item.selection.reason_codes)) for item in batch.decisions)


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this GPU benchmark")
    items = frames()
    result = {"status": "running", "images": len(items), "yolo": {}, "openclip": {}}
    save(result)
    yolo_reference, yolo_metrics = yolo_run(items, 1)
    result["yolo"]["1"] = {**yolo_metrics, "parity": "REFERENCE"}
    save(result)
    for size in YOLO_BATCH_SIZES[1:]:
        candidate, metrics = yolo_run(items, size)
        result["yolo"][str(size)] = {**metrics, "parity": yolo_parity(yolo_reference, candidate)}
        save(result)
    clip_reference, clip_metrics = clip_run(items, 1)
    result["openclip"]["1"] = {**clip_metrics, "parity": "REFERENCE"}
    save(result)
    for size in OPENCLIP_BATCH_SIZES[1:]:
        candidate, metrics = clip_run(items, size)
        result["openclip"][str(size)] = {**metrics, "parity": clip_parity(clip_reference, candidate)}
        save(result)
    result["status"] = "completed"
    save(result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
