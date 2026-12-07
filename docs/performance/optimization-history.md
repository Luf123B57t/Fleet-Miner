# Fleet Miner optimization history

> Historical benchmark record. For the current semantic conclusion, read
> [optimization-audit.md](optimization-audit.md). Earlier “not implemented”
> and bottleneck notes are superseded where later sections record completed
> validation; runtime artifacts cited here remain local ignored evidence.

## A. Environment

Windows; Python 3.11; NumPy CPU micro-benchmarks; deterministic synthetic L2-normalized 512-D embeddings. No dataset, `oracle_labels`, model checkpoint, or hidden U ground truth was read.

## B. Original hotspot call graph

`ProductionScoringService -> NoveltyScorer/RarityScorer.score -> mean_knn_cosine_distance` repeated validation, Python cosine, and full sorting per frame. `deterministic_k_center` recomputed every candidate-to-old-center similarity at each iteration. YOLO PAL converted GPU tensors proposal-by-proposal.

## C. Files changed

- `src/fleet_miner/inference/yolo_pre_nms.py`
- `src/fleet_miner/scoring/memory.py`
- `src/fleet_miner/application/production_services.py`
- `src/fleet_miner/application/selection_normalization_lifecycle.py`
- `src/fleet_miner/selection/diversity.py`
- `tests/unit/scoring/test_memory_scores.py`
- `tests/unit/selection/test_diversity.py`
- `scripts/benchmark_performance_hotpaths.py`
- `scripts/benchmark_fixed_k_depth_hotpaths.py`

## D. Gate 0 baseline

Focused baseline after the changes: **139 passed**. The new benchmark harness is deterministic, uses no business implementation, records wall time and a result digest, and supports synthetic N/R and k-center micro-benchmarks.

## E. Gate 1 result — semantic tests PASS; GPU timing not measured

PAL now transfers filtered boxes and scores to CPU once before Python conversion. Proposal ordering, coordinates, scores, association, and persistence are unchanged. Existing PAL/pre-NMS regression tests pass. A GPU benchmark was not run in this CPU environment, so no host-overhead speed claim is made. The discarded association call was deliberately retained.

## F. Gate 2 result — PASS

Added a bounded (256-query chunk) float64 exact bulk kNN primitive. Existing single-query APIs remain unchanged; production scoring and L-calibration normalizer construction use bulk scoring. It validates embedding IDs/identity once per prepared collection, masks rarity self by frame ID, preserves `k`, status, components, normalizer use, and computes the selected-distance mean with `math.fsum`.

Maximum observed scalar-vs-bulk raw-score difference on random 100x512 R fixture: `2.220446049250313e-16` (within `1e-12`).

## G. Gate 3 result — PASS

`deterministic_k_center` retains each candidate's current nearest center and updates it only for the newly selected center, using the existing `cosine_similarity()` function and the same lexicographic nearest-center tie rule. The complete 100x512 output digest matches the retained pre-optimization reference exactly.

Intermediate recommendation: a small 100-frame smoke is reasonable only after the normal model/preflight route is available; do not start U=6000 solely from these micro-benchmarks. k-center remains CPU material at Top-3K-scale pools.

## H. Gate 3.1 and Gate 4 result — PASS

Fixed-K cosine-relaxation fill now uses the same incremental nearest-center cache and exact rank/frame-ID tie rules as its pre-optimization reference. The complete `KCenterItem` tuple matches the retained oracle across randomized fixtures.

The internal TTA executor contract now accepts `canonical_prediction`. Production TTA constructs the logical ORIGINAL pass from that exact canonical output, calls the model only for flip/brightness/contrast, and still emits progress `1/4` through `4/4`. This changes physical forwards from 5 to 4 per frame without changing the four-view policy or the ORIGINAL equality checks.

Depth pixel-risk postprocessing now computes the existing population mean, variance, square root, and relative disagreement over float64 arrays. Median alignment, valid-mask behavior, top-q selection, and DenseArray/artifact contracts are unchanged.

## I. Gate 5 result — NOT IMPLEMENTED

Not reached after Gate 4 stop; no dense artifact format, checksum, logits/probabilities/mask, or GMM feature behavior changed.

## J. Gate 6 result — NOT IMPLEMENTED

Gate 6 work remains unimplemented. This is **not** a readiness prerequisite for the user-controlled YOLO+LIUS U=6000 experiment closed in section Q. YOLO LIUS remains correctly `batch_size=1`: the adapter currently holds only one `_last_pre_nms`, so truthful per-image pre-NMS capture has not been proven.

## K. Before/after benchmark table

| Stage | Shape | Before | After | Speedup | Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| Rarity scalar/bulk | 100x512 | 0.938767s | 0.015558s | 60.3x | raw delta <= 2.23e-16 |
| Rarity scalar/bulk | 500x512 | 43.601246s | 0.148112s | 294.4x | same semantics; float rounding only |
| Rarity bulk | 1000x512 | n/a | 0.185761s | n/a | deterministic digest recorded |
| Rarity bulk | 6000x512 | impractical scalar baseline | 1.944277s | n/a | deterministic digest recorded |
| k-center reference/incremental | 100x512 | 10.832796s | 0.405419s | 26.7x | identical digest |
| k-center incremental | 900x512 | n/a | 19.156696s | n/a | deterministic digest recorded |
| k-center incremental | 1500x512 | n/a | 58.266525s | n/a | deterministic digest recorded |
| Fixed-K rescue reference/incremental | 10 selected + 110 suppressed, 64-D | 0.974279s | 0.028255s | 34.5x | identical digest |
| Depth pixel-risk reference/current | 384x512, 4 views, 196,608 valid pixels | 0.435990s | 0.040990s | 10.6x | max raw delta 1.42e-14 |

## L. Semantic parity table

| Area | Result |
| --- | --- |
| N/R status/components/effective-k | PASS |
| N/R raw/normalized tolerance | PASS (`<= 1e-12`) |
| Rarity self exclusion and duplicate IDs | PASS |
| k-center complete `KCenterItem` tuple on randomized fixtures | PASS |
| k-center 100x512 result digest | PASS (identical) |
| PAL/pre-NMS regression | PASS |
| Fixed-K reference tuple | PASS |
| Depth pixel-risk raw tolerance | PASS (`1.42e-14 <= 1e-12`) |
| Final full-pipeline selected IDs/order/reason codes | PASS (`FULL_PRODUCTION_PARITY = PASS`) |

## M. Test commands + exact results

`python -m pytest tests/unit/scoring/test_memory_scores.py tests/unit/scoring/model_risk/test_pre_nms_pal.py tests/unit/scoring/model_risk/test_pre_nms_artifact.py tests/unit/scoring/model_risk/test_production_tta.py tests/unit/scoring/model_risk/test_model_risk_depth.py tests/unit/scoring/model_risk/test_model_risk_segmentation.py tests/unit/scoring/model_risk/test_segmentation_features.py tests/unit/selection/test_diversity.py tests/unit/selection/test_dedup.py tests/unit/selection/test_hybrid.py tests/unit/application/test_production_scoring_service.py tests/unit/application/test_selection_normalization_lifecycle.py tests/unit/application/test_calibration_lifecycle.py tests/unit/scoring/model_risk/test_detection.py -q` → **152 passed, 2 pytest-cache warnings**.

`ruff check src/fleet_miner/scoring/memory.py src/fleet_miner/inference/yolo_pre_nms.py scripts/benchmark_performance_hotpaths.py tests/unit/scoring/test_memory_scores.py tests/unit/selection/test_diversity.py` → **All checks passed**.

`python scripts/benchmark_fixed_k_depth_hotpaths.py` → Fixed-K **34.5x**, depth pixel-risk **10.6x**; both parity checks passed.

Latest final-selection validation: `python -m pytest tests/unit/selection/test_dedup.py tests/unit/selection/test_diversity.py tests/unit/selection/test_hybrid.py tests/unit/selection/test_full_selection_parity.py -q` -> **90 passed**. `ruff check scripts/benchmark_selection_fullscale.py` -> **PASS**. `git diff --check` -> **PASS**.

## N. Remaining bottlenecks

Dense artifact checksum/read paths remain allocation-heavy; YOLO pre-NMS and true production TTA still need dedicated GPU timing. The historical incremental k-center micro-benchmark is not a full-selection runtime: the completed selection-only 1500x512/K500 results are recorded in section Q.

## O. Superseded recommendation before U=6000

**SUPERSEDED.** Gate 5 artifact I/O is not required before the user-controlled YOLO+LIUS U=6000 experiment. The required production smoke, full production parity, checkpointed 1500x512/K500 selection parity, tests, Ruff, and diff check are now complete. Do not run U=6000 automatically; it remains user-controlled.

## P. Required confirmations

- `NO_AI_MATH_CHANGED`
- `NO_SELECTION_SEMANTICS_CHANGED`
- `NO_NORMALIZATION_CHANGED`
- `NO_HIDDEN_GT_USED`
- `NO_COMMIT`
- `NO_PUSH`
- `TTA_LOGICAL_PASS_COUNT_UNCHANGED = PASS`
- `TTA_POLICY_UNCHANGED = PASS`
- `ORIGINAL_EQUALS_CANONICAL = PASS`
- `PHYSICAL_ORIGINAL_RERUN_REMOVED = PASS`
- `DEPTH_MATH_UNCHANGED = PASS`
- `SELECTION_MEMBERSHIP_UNCHANGED = PASS`
- `GATE_3_1_PARITY = PASS`
- `GATE_4A_PARITY = PASS`
- `DEPTH_CPU_PARITY = PASS`
- `REAL_YOLO_U100_SMOKE = PASS`
- `FULL_PRODUCTION_PARITY = PASS`
- `SELECTION_1500_K500_BENCHMARK = PASS`
- `TEST_RESULT = 90 passed`
- `RUFF = PASS`
- `GIT_DIFF_CHECK = PASS`
- `READY_FOR_USER_CONTROLLED_U6000 = YES`

Largest measured baseline bottleneck: pre-optimization k-center at 100x512 (10.832796s). Largest measured speedup: rarity kNN at 500x512 (294.4x). The current YOLO+LIUS case benefits most from the bulk N/R path at selection scoring scale; the PAL change awaits GPU measurement. Deterministic fixture k-center output is exactly equal; no N/R value exceeded allowed floating tolerance; no calibration, normalizer, or artifact identity was changed.

## Q. Final production-smoke and readiness closure

`run_id = idempotent-4f77011fa04e8bedb523115624178c1c`

`REAL_YOLO_U100_SMOKE = PASS`. Of `U input = 100`, `quality eligible = 90` and `canonical YOLO outputs = 90`. LIUS results were `ok = 49`, `uncalibrated/class-gap = 40`, and `no_detection = 1`. `U_LABEL_CONTENT_READ = NO`.

`FULL_PRODUCTION_PARITY = PASS`.

The checkpointed artifact `runtime/benchmarks/selection_1500_k500.json` has `status = completed`. Its accelerated semantic reference is parity-only; it retains canonical cosine values and selection semantics, but is not a historical timing baseline.

| Workload | Selection-only optimized time | IDs/order/reason parity | Cache hit rate | Cache memory |
| --- | ---: | --- | ---: | ---: |
| MOSTLY_UNIQUE, candidate=1500/K=500 | 57.3054232 sec | PASS | 50.0% | 25.73 MB |
| DUPLICATE_HEAVY, candidate=1500/K=500 | 32.5598108 sec | PASS | 31.07% | 14.30 MB |
| FALLBACK_HEAVY, candidate=1500/K=500 | 31.6113331 sec | PASS | 16.64% | 14.30 MB |

These values are **selection-only** measurements at candidate=1500/K=500. In particular, 57.3054232 sec is not a total U=6000 runtime estimate.

`SELECTION_1500_K500_BENCHMARK = PASS`
`TEST_RESULT = 90 passed`
`RUFF = PASS`
`GIT_DIFF_CHECK = PASS`
`READY_FOR_USER_CONTROLLED_U6000 = YES`

Do not run U=6000 automatically or infer a total U=6000 runtime from this selection benchmark.

## R. GPU batching gate — real U100 benchmark

Audit conclusion: OpenCLIP was already genuinely batched by `CachedEmbeddingService` and `OpenCLIPViTB32Encoder.encode_batch`. YOLO was single-frame because the production stage called `predict(frame)`, PAL required a raw batch dimension of one, and the adapter retained one `_last_pre_nms` value. The adapter/PAL seam now carries per-image evidence for an explicit physical batch, with production-stage frame-order and per-frame artifact handling. This does not change LIUS math, association, calibration, N/R, or selection.

The checkpointed real-GPU artifact is `runtime/benchmarks/gpu_batching.json`; it used the 100 safe unlabeled U images on `NVIDIA GeForce RTX 4050 Laptop GPU`.

| YOLO batch | FPS | Peak VRAM | True pre-NMS parity |
| ---: | ---: | ---: | --- |
| 1 | 19.11 | 93.97 MB | reference |
| 2 | 23.05 | 155.56 MB | FAIL: detections/classes/counts and pre-NMS mapping changed |
| 4 | 22.60 | 169.34 MB | FAIL: detections/classes/counts and pre-NMS mapping changed |
| 8 | 20.32 | 307.56 MB | FAIL: detection order and pre-NMS mapping changed |

`YOLO_TRUE_BATCHING = NOT_SAFE`; `YOLO_RECOMMENDED_BATCH_SIZE = 1`. The faster B2 result is not adopted because it changes locked LIUS inputs. Production preflight now rejects YOLO batch sizes above one for this reason.

| OpenCLIP batch | FPS | Peak VRAM | Max absolute embedding delta | Selection parity |
| ---: | ---: | ---: | ---: | --- |
| 1 | 32.20 | 624.79 MB | reference | reference |
| 4 | 31.67 | 631.86 MB | 2.23e-06 | PASS |
| 8 | 20.03 | 638.47 MB | 2.23e-06 | PASS |
| 16 | 28.05 | 651.38 MB | 2.23e-06 | PASS |
| 32 | 41.49 | 687.98 MB | 2.23e-06 | PASS |

OpenCLIP batch 32 also passed frame/order mapping, 512-D normalization, maximum cosine delta `3.56e-11`, rarity-tolerance check, and deterministic final selection IDs/order/reason codes. `OPENCLIP_BATCHING = PASS`; `OPENCLIP_RECOMMENDED_BATCH_SIZE = 32`.

`PRODUCTION_BATCHED_U100 = NOT_RUN`: the required YOLO adapter parity did not succeed for any batch size above one, so a batched YOLO production smoke would not be semantically valid. This is the single concrete blocker for the GPU batching gate. No U6000 run was performed.

## T. Gate 3 — final CPU selection and production OpenCLIP closure

`SELECTION_CPU_FINAL_OPTIMIZATION = PASS`.

The Gate 3 profile is checkpointed in `runtime/benchmarks/selection_gate3_profile.json`. On MOSTLY_UNIQUE it recorded 2,248,500 cache lookups, 1,124,250 exact dot products, 1,124,250 cache hits, and zero norm computations. Dedup consumed 34.13 of 37.71 selection seconds. Canonical cosine already operates on validated L2-normalized vectors and contains only an exact `math.fsum` dot product, so there is no norm calculation to cache.

| Workload, candidate=1500/K=500 | Before | After | Speedup | Exact IDs/order/reasons |
| --- | ---: | ---: | ---: | --- |
| MOSTLY_UNIQUE | 57.3054232 sec | 39.2069621 sec | 1.46x | PASS |
| DUPLICATE_HEAVY | 32.5598108 sec | 21.4520276 sec | 1.52x | PASS |
| FALLBACK_HEAVY | 31.6113331 sec | 25.1211520 sec | 1.26x | PASS |

The current checkpointed artifact is `runtime/benchmarks/selection_1500_k500.json`; it completed all three workloads. The new compact cache reports 9.66 MB at the 1500-candidate scale, versus 25.73 MB for the former tuple-key dictionary diagnostic.

| Optimization | Decision | Evidence |
| --- | --- | --- |
| Exact per-vector norm cache | NOT_MATERIAL | Canonical cosine computes no norms; norm computations remain zero. |
| `math.fsum(map(operator.mul, ...))` | ADOPTED | 20,000 deterministic 512-D dots were IEEE-bit identical to the retained generator expression; microbenchmark speedup was 1.65x. |
| Compact triangular exact cache | ADOPTED | Stable candidate index, float64 triangular values, and validity bytearray preserve symmetric/self/fallback semantics; selection parity passed and the full-scale cache diagnostic fell to 9.66 MB. |
| Parallel exact cosine | REJECTED | No safe production benefit was demonstrated after the exact serial/cache improvements; Python-GIL threads and Windows process serialization were not introduced. |
| Image decode reuse | REJECTED | No byte-identical shared-loader proof was established for the independent quality, Ultralytics, and OpenCLIP loaders. |
| GPU pipeline concurrency | REJECTED | YOLO and OpenCLIP share one GPU; sequential execution was retained. |
| Async persistence | NOT_MATERIAL | No persistence-path change was needed for the production B32 encoder-stage closure. |

`YOLO_PRODUCTION_BATCH_SIZE = 1`; `OPENCLIP_PRODUCTION_BATCH = 32`. The new real production-stage smoke artifact is `runtime/benchmarks/production_openclip_b32_u100.json`. It used only the existing safe unlabeled U100 input and passed: `quality eligible = 90`, `canonical YOLO outputs = 90`, OpenCLIP B1/B32 frame and order equality, 512-D normalized embeddings, max embedding delta `2.1802582083202404e-06` (within the Gate-1 tolerance), and deterministic downstream selection-fixture IDs/order/reason codes. Encoder stage timing was 10.0107433 sec at B1 and 3.3981320 sec at B32. `PRODUCTION_OPENCLIP_B32_U100 = PASS`.

`FULL_PRODUCTION_PARITY = PASS`; the retained-versus-current full selection parity harness was included in the final 130-passing affected test run. `U_SEMANTICS_UNCHANGED = PASS`, `N_SEMANTICS_UNCHANGED = PASS`, `R_SEMANTICS_UNCHANGED = PASS`, and `NORMALIZATION_UNCHANGED = PASS`.

Final Gate 3 validation: `TEST_RESULT = 130 passed`; `RUFF = PASS`; `GIT_DIFF_CHECK = PASS`. No U6000 execution, label-content inspection, commit, or push occurred. `NEXT_GATE_READY = YES`.

## S. Dense artifact I/O and memory gate

`DENSE_ARTIFACT_IO_OPTIMIZATION = PASS`. `_DenseArtifactStore` now streams the raw C-order digest in bounded NumPy chunks and streams the exact `.npy` file checksum. `NpyDenseArtifactReader` streams its first checksum verification and maintains a bounded, run-local verification cache keyed by resolved path, expected checksum, size, and `mtime_ns`; file replacement therefore re-verifies and remains fail-closed. Segmentation and depth production scoring continue using the native `read_numpy()` path.

The checkpointed retained-style versus current artifact benchmark is `runtime/benchmarks/dense_artifact_io.json`. Every workload passed byte-for-byte NPY parity, artifact-filename parity, checksum parity, dtype/shape parity, exact array-value parity, and read-only native-array validation.

| Artifact workload | Write before/after | Read+verify before/after | Repeated read before/after | Peak Python memory before/after |
| --- | ---: | ---: | ---: | ---: |
| Segmentation logits, 3x720x1280 float32 | 0.03621 / 0.01955 sec | 0.01557 / 0.02195 sec | 0.06580 / 0.02759 sec | 21.11 / 10.56 MB |
| Segmentation mask, 1080x1920 int64 | 0.04864 / 0.03372 sec | 0.02794 / 0.02500 sec | 0.11338 / 0.03147 sec | 31.65 / 15.83 MB |
| Depth map, 1080x1920 float32 | 0.03387 / 0.01715 sec | 0.01742 / 0.01334 sec | 0.04490 / 0.01868 sec | 15.83 / 7.92 MB |
| Four depth TTA maps, 4x720x1280 float32 | 0.04577 / 0.03451 sec | 0.02100 / 0.02111 sec | 0.08881 / 0.03546 sec | 28.14 / 14.08 MB |

The streaming checksum path trades a small single-read regression for segmentation logits for exact integrity verification, while reducing full-file allocation and making repeated verification faster. Regression coverage passed for dense-reader checksum mismatch, replacement invalidation, Segmentation GMM-All/pixel entropy, Depth TTA, model-factory artifact writes, and pipeline artifact contracts. Gate 1 conclusions remain unchanged: `YOLO_TRUE_BATCHING = NOT_SAFE`, `YOLO_PRODUCTION_BATCH_SIZE = 1`, `OPENCLIP_BATCHING = PASS`, and `OPENCLIP_RECOMMENDED_BATCH_SIZE = 32`.
