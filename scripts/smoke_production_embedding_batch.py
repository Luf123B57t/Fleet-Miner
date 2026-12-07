"""Run the production stage boundaries on the safe unlabeled U100 fixture.

YOLO remains physical batch size one; only the independently configured
CachedEmbeddingService batch is varied for the B1/B32 parity comparison.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fleet_miner.application.orchestrator import OrchestrationStage  # noqa: E402
from fleet_miner.application.ports import ModelConfigCommand, QualityConfigCommand  # noqa: E402
from fleet_miner.application.production_stages import ProductionPipelineStages  # noqa: E402
from fleet_miner.data.models import FrameRecord  # noqa: E402
from fleet_miner.domain.enums import PerceptionTask  # noqa: E402
from fleet_miner.inference.cache import CachedEmbeddingService, VersionedEmbeddingCache  # noqa: E402
from fleet_miner.inference.detector import UltralyticsYOLODetectionAdapter  # noqa: E402
from fleet_miner.inference.embedding import EmbeddingExtractor, OpenCLIPViTB32Encoder  # noqa: E402
from fleet_miner.inference.quality import QualityChecker  # noqa: E402
from fleet_miner.scoring.model_risk.pre_nms import PreNMSConfig  # noqa: E402
from scripts.benchmark_gpu_batching import clip_parity  # noqa: E402

IMAGE_ROOT = ROOT / "runtime" / "temp" / "gate4d_smoke" / "unlabeled" / "images"
YOLO_CHECKPOINT = ROOT.parent / "test_data" / "demo" / "yolo11s.pt"
OPENCLIP_CHECKPOINT = ROOT / "runtime" / "models" / "openclip-vit-b-32" / "ViT-B-32-openclip-state-dict.pth"
OUTPUT = ROOT / "runtime" / "benchmarks" / "production_openclip_b32_u100.json"


def _frames() -> tuple[FrameRecord, ...]:
    paths = tuple(sorted(IMAGE_ROOT.glob("*.jpg")))
    if len(paths) != 100:
        raise RuntimeError(f"expected 100 safe unlabeled images, found {len(paths)}")
    return tuple(
        FrameRecord(dataset_id="production-openclip-b32-u100", frame_id=path.stem, native_id=path.stem, image_uri=str(path))
        for path in paths
    )


def _context(*, frames: tuple[FrameRecord, ...], completed: dict, perception=None):
    return SimpleNamespace(
        run_id="production-openclip-b32-u100",
        completed=completed,
        perception=perception,
        progress=None,
        command=SimpleNamespace(
            model=ModelConfigCommand(
                model_version="yolo11s", device="CUDA", batch_size=1,
                perception_task=PerceptionTask.DETECTION, model_id="yolo11s", model_family="YOLO",
                checkpoint_ref=str(YOLO_CHECKPOINT),
            ),
            quality=QualityConfigCommand(),
        ),
    )


def _embedding_service(batch_size: int) -> CachedEmbeddingService:
    return CachedEmbeddingService(
        extractor=EmbeddingExtractor(OpenCLIPViTB32Encoder(
            pretrained_tag="local-checkpoint", encoder_version="v1", device="cuda:0", checkpoint_ref=str(OPENCLIP_CHECKPOINT),
        )),
        cache=VersionedEmbeddingCache(),
        batch_size=batch_size,
    )


def _run_embedding(frames: tuple[FrameRecord, ...], completed: dict, batch_size: int):
    stages = ProductionPipelineStages(
        datasets=None, quality_checker=QualityChecker(), embedding_extractor=_embedding_service(batch_size), persistence=None,
    )
    started = time.perf_counter()
    result = stages.embedding(_context(frames=frames, completed=completed))
    return tuple(result["embeddings"].values()), time.perf_counter() - started


def main() -> None:
    frames = _frames()
    stages = ProductionPipelineStages(
        datasets=None, quality_checker=QualityChecker(), embedding_extractor=None, persistence=None,
    )
    indexed = {"frames": frames}
    quality = stages.quality(_context(frames=frames, completed={OrchestrationStage.INGESTION: indexed}))
    yolo = UltralyticsYOLODetectionAdapter(
        model_id="yolo11s", model_name="YOLO11s", model_version="yolo11s", checkpoint_ref=str(YOLO_CHECKPOINT),
        confidence_threshold=0.25, device="cuda:0", pre_nms_config=PreNMSConfig(),
    )
    perception_context = _context(
        frames=frames,
        completed={OrchestrationStage.INGESTION: indexed, OrchestrationStage.QUALITY: quality},
        perception=yolo,
    )
    perception = stages.perception(perception_context)
    completed = {
        OrchestrationStage.INGESTION: indexed,
        OrchestrationStage.QUALITY: quality,
        OrchestrationStage.PERCEPTION: perception,
    }
    b1, b1_seconds = _run_embedding(frames, completed, 1)
    b32, b32_seconds = _run_embedding(frames, completed, 32)
    parity = clip_parity(b1, b32)
    payload = {
        "status": "completed",
        "u_input": len(frames),
        "quality_eligible": len(quality["eligible_frame_ids"]),
        "canonical_yolo_outputs": len(perception["predictions"]),
        "yolo_batch_size": 1,
        "openclip_batch_size": 32,
        "openclip_b1_wall_sec": b1_seconds,
        "openclip_b32_wall_sec": b32_seconds,
        "openclip_selection_fixture_parity": parity,
        "production_stage_contract_pass": (
            len(quality["eligible_frame_ids"]) == 90
            and len(perception["predictions"]) == 90
            and all(parity[key] for key in ("FRAME_IDS_EQUAL", "ORDER_EQUAL", "DIMENSION_512", "NORMALIZED", "FINAL_SELECTION_IDS_EQUAL", "FINAL_SELECTION_ORDER_EQUAL", "REASON_CODES_EQUAL"))
            and parity["max_abs_embedding_delta"] <= 1e-5
        ),
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    if not payload["production_stage_contract_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
