# Fleet Miner

Fleet Miner is an active-learning data-mining service for fleet-camera imagery.
It prioritizes frames for annotation using task-specific model risk (`U`),
Known-Memory novelty (`N`), current-pool rarity (`R`), and deterministic batch
refinement.

## Pipeline

```text
quality -> perception -> model risk U
OpenCLIP embeddings -> novelty N + rarity R
normalize U/N/R -> base score -> Top-nK -> temporal -> dedup
-> deterministic diversity -> soft quota -> Fixed-K
```

Supported perception tasks are detection (YOLO and NMS-free adapters), semantic
segmentation (SegFormer), and depth estimation (Depth Anything).

## Project layout

- `src/fleet_miner/` — FastAPI application, domain, inference, scoring, and selection.
- `frontend/` — React user interface.
- `tests/` — unit, integration, and contract coverage.
- `scripts/` — reproducible benchmarks, evidence collection, and maintenance tools.
- `docs/` — architecture, performance, deployment, and history documentation.
- `packaging/` — portable Windows launcher/build inputs.
- `runtime/` — ignored local databases, models, calibration, artifacts, and benchmarks.

## Dataset

Datasets are **not included** in this repository. Images, annotations, depth maps,
and locally prepared dataset subsets must be downloaded or prepared separately.
Use the official sources below:

| Dataset | Official download source | Dataset profile |
| --- | --- | --- |
| nuScenes Mini (`v1.0-mini`) | [nuScenes](https://www.nuscenes.org/nuscenes#download) | [`nuscenes_mini.yaml`](configs/datasets/nuscenes_mini.yaml) |
| BDD100K | [BDD100K download instructions](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst) | [`bdd100k.yaml`](configs/datasets/bdd100k.yaml) |
| Waymo Open Dataset | [Waymo downloads](https://waymo.com/open/download/) | [`waymo_open.yaml`](configs/datasets/waymo_open.yaml) |
| KITTI Depth | [KITTI Depth Prediction](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction) | [`kitti_depth.yaml`](configs/datasets/kitti_depth.yaml) |

Store datasets under ignored `data/` for local development or `runtime/data/`
for Docker deployments. Set `NUSCENES_ROOT`, `BDD100K_ROOT`, `WAYMO_ROOT`, or
`KITTI_DEPTH_ROOT` to the corresponding server-visible dataset root when using
these profiles. The profiles in `configs/datasets/` define the expected layout.

The Waymo profile expects Perception TFRecord data (v1). The KITTI depth profile
expects paired `images/` and `ground_truth/` directories. Official downloads
provide the original datasets; project-specific demo and evaluation subsets
require their own split and preprocessing steps. Follow each publisher's access
requirements and license terms.

## Local development

Create an environment, install dependencies, then run the API and frontend
using the project-specific commands in `Makefile` or the frontend package
scripts. The root `fleet_miner` shim deliberately supports source-tree imports;
installed deployments use the `src/` package directly.

```powershell
python -m pytest -q
python -m ruff check src tests scripts
```

## Server configuration

Copy `.env.example` to `.env` and configure server-visible paths for the
dataset, artifact store, calibration, and OpenCLIP checkpoint.

```dotenv
DEVICE=auto
EMBEDDING_CHECKPOINT_REF=/server/models/ViT-B-32-openclip-state-dict.pth
EMBEDDING_BATCH_SIZE=32
```

`EMBEDDING_BATCH_SIZE` controls only physical OpenCLIP embedding batches. The
validated default is `32`, but it may be reduced for a smaller server GPU.
YOLO model batch size remains `1`: larger YOLO batches are unsafe because they
failed the required true pre-NMS/LIUS parity checks.

Docker Compose passes `EMBEDDING_BATCH_SIZE` independently to the backend.
Models and checkpoints must be mounted as server-visible local files; the
service does not download production checkpoints automatically.

## Documentation

- [Architecture](docs/architecture.md)
- [Optimization semantic audit](docs/performance/optimization-audit.md)
- [Optimization history](docs/performance/optimization-history.md)
- [Windows portable deployment](docs/deployment/windows-portable.md)

Do not commit runtime data, model binaries, calibration databases, or generated
benchmark artifacts. No U=6000 run is started by repository tooling.
