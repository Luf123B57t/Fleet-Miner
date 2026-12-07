# Evidence policy

`reports/` is reserved for small, sanitized, reproducible evidence that is
safe to track. Runtime databases, model checkpoints, calibration artifacts,
image data, and benchmark traces stay under ignored `runtime/` storage.

Production evidence must be generated on its target environment through the
canonical application pipeline. Do not fabricate model or dataset results.
