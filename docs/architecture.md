# Fleet Miner architecture

Fleet Miner is a modular-monolith active-learning service for fleet imagery.
The React frontend calls the FastAPI backend; durable run state, canonical
outputs, and selections are stored through the application persistence layer.

```text
Fleet frames
  -> ingestion -> quality/eligibility -> perception
  -> task-specific model risk U
  -> OpenCLIP embeddings -> novelty N + rarity R
  -> independent U/N/R normalization -> base score -> Top-nK
  -> temporal guard -> cosine dedup -> deterministic k-center diversity
  -> soft quota -> deterministic Fixed-K -> review/export
```

`U`, `N`, and `R` remain separate signals. Diversity is batch-level refinement
and is never folded into a frame score.

## Perception and model risk

| Task | Production adapters | Model-risk route |
| --- | --- | --- |
| Detection | YOLO, DETR/NMS-free | YOLO final detections plus truthful pre-NMS LIUS; NMS-free TTA detection disagreement |
| Segmentation | SegFormer | Pixel entropy and GMM-All |
| Depth | Depth Anything | TTA relative disagreement |

## Operational boundaries

- The API and application services own run lifecycle, preflight, progress,
  idempotency, and persistence.
- Inference adapters own model/checkpoint execution and canonical outputs.
- Scoring owns task-specific U, Known-Memory novelty, and current-pool rarity.
- Selection owns ranking and deterministic refinement.
- Runtime data, models, calibration, and generated artifacts are local ignored
  state; they are not source-controlled evidence.

## Production constraints

YOLO detection remains physical batch size `1`: larger batches did not preserve
truthful pre-NMS evidence required by LIUS. OpenCLIP embedding batching is
independent and is configured through `EMBEDDING_BATCH_SIZE`; `32` is the
validated server recommendation.

For semantic and performance evidence, see the
[optimization audit](performance/optimization-audit.md) and
[optimization history](performance/optimization-history.md).
