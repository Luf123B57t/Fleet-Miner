# Windows portable runtime

`packaging/prepare_portable_runtime.ps1` creates a relocatable Windows runtime
with an embedded CPython distribution, a local wheelhouse installation, the
Fleet Miner launcher, and a build manifest under the requested output root.

The preparation script is rerunnable and reuses cached inputs. Supply an
explicit output directory, host Python executable, and approved local OpenCLIP
checkpoint; do not place checkpoints or generated release binaries in Git.

Before distribution, run the script's built-in import, device, and production
OpenCLIP smoke checks. The generated `Fleet Miner.exe`, `bin/`, and `obj/`
content are local build outputs and remain ignored.

For server deployment, configure `EMBEDDING_BATCH_SIZE=32` independently from
the YOLO model batch. YOLO detection must remain batch size `1` to preserve the
pre-NMS/LIUS contract.
