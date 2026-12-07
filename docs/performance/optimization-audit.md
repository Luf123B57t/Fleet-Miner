# Optimization semantic audit

## Decision

- `CORE_ALGORITHM_CHANGED = NO`
- `BITWISE_ALL_NUMERICS_UNCHANGED = NO`

The latter is intentional and bounded: float64 bulk matrix multiplication and
GPU OpenCLIP B32 can change floating reduction/order at a small scale. They do
not change the acquisition algorithm, locked tolerance checks, or downstream
selection observables.

## Audit matrix

| Area | Old behavior | Current behavior | Contract and evidence | Verdict |
| --- | --- | --- | --- | --- |
| N/R bulk kNN | Per-query validated Python cosine distances and sort. | Bounded float64 matrix chunks, self masking by frame ID, `np.partition`, sorted selected distances and `math.fsum`. | Same mean cosine distance, requested/effective `k`, metadata checks, self exclusion, statuses/components and normalization; raw delta <= `1e-12`. BLAS reduction is not bitwise-identical. | NUMERICALLY_EQUIVALENT_WITH_LOCKED_TOLERANCE |
| Deterministic k-center | Recomputed candidate-to-every-center similarities. | Retains each candidate's nearest exact cached center and updates only against the new center. | Same first center, max-min cosine rule, nearest-center tie and candidate frame-ID tie; retained-reference output matches. | EXACT_IMPLEMENTATION_EQUIVALENT |
| Fixed-K rescue | Recomputed max-min comparisons over cosine-suppressed candidates. | Incremental nearest-center state. | Same cosine-suppressed-only rescue domain; temporal/hard failures excluded; same upstream-rank then frame-ID ties. | EXACT_IMPLEMENTATION_EQUIVALENT |
| Exact cosine cache | Tuple-key dictionary cache. | Run-local tuple fallback plus stable-index triangular float64 cache and validity bitmap. | Symmetric/self identity preserved; cache values originate only in `cosine_similarity`; full 1500/K500 IDs/order/reasons pass. | EXACT_IMPLEMENTATION_EQUIVALENT |
| Cosine dot primitive | `math.fsum(a * b for ...)`. | `math.fsum(map(operator.mul, ...))`. | Deterministic 512-D parity test compares IEEE `float.hex()` values. | EXACT_IMPLEMENTATION_EQUIVALENT |
| Detection TTA original pass | Canonical prediction was physically recomputed. | Reuses the already produced canonical prediction; flip, brightness and contrast still execute. | Logical policy remains ORIGINAL/FLIP/BRIGHTNESS/CONTRAST; original equality and aggregation assertions remain. | EXECUTION_ONLY |
| Depth pixel risk | Python population statistics per valid pixel. | Float64 vectorized population mean/variance/std and relative disagreement. | Same alignment, valid mask, top-q and ECDF/status; max raw delta <= `1e-12`. | NUMERICALLY_EQUIVALENT_WITH_LOCKED_TOLERANCE |
| Dense artifact I/O | Full-array and full-file byte materialization for digest/verification. | Streaming C-order digest, streaming checksum, bounded immutable-file verification cache. | NPY bytes, filename identity, checksum, dtype, shape, values and read-only contract pass. | EXECUTION_ONLY |
| YOLO batching | Single-frame production execution. | Batch-capable adapter seam, while production preflight rejects YOLO batch >1. | B2/B4/B8 failed true pre-NMS/LIUS parity and are not active production behavior. | GUARDRAIL_ONLY |
| OpenCLIP batching | Single embedding forward per frame. | Cached embedding service batches physical encoder work independently of YOLO. | Same checkpoint/preprocessing and normalized 512-D contract. B32 is not bitwise-identical (max observed delta `2.1802582083202404e-06`), but selection IDs/order/reason codes pass exactly. | NUMERICALLY_EQUIVALENT_WITH_LOCKED_TOLERANCE |

## Preserved authority

U remains task-specific model risk, N remains novelty against Known Memory, and
R remains current-pool rarity. Diversity is batch refinement and is not folded
into U/N/R. Detection LIUS remains final YOLO detections plus truthful pre-NMS
evidence. No hidden-ground-truth logic was added.

The historical measurements and run evidence are retained in
[optimization-history.md](optimization-history.md). Runtime checkpoints,
calibration, models, and local benchmark artifacts remain ignored local state.
