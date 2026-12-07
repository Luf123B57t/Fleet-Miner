# Fleet Miner — P-221

Fleet Miner là hệ thống **Active Learning Data Mining** cho dữ liệu camera từ
fleet. Hệ thống ưu tiên frame cần gán nhãn bằng **model risk/uncertainty (U)**,
**novelty so với Known Memory (N)** và **rarity trong pool hiện tại (R)**, sau đó
lọc trùng và chọn một batch đa dạng theo ngân sách Top-K.

**Repository chỉ lưu source code, cấu hình mẫu, tài liệu và test. Không lưu
dataset, ảnh/nhãn thật, checkpoint mô hình hay dữ liệu runtime.** Tải dataset
riêng từ các nguồn chính thức bên dưới.

## Pipeline và phạm vi

```text
React + TypeScript → FastAPI → RunService
  → INGESTION → QUALITY → PERCEPTION → EMBEDDING
  → SCORING → SELECTION → PERSISTENCE → Review / Export

Perception → model risk U
OpenCLIP embeddings → Known-Memory novelty N + current-pool rarity R
Normalize U/N/R → base score → Top-nK → temporal guard → cosine dedup
  → deterministic diversity → soft quota → Fixed-K
```

Các task chính: detection (YOLO, DETR/NMS-free), semantic segmentation
(SegFormer) và depth estimation (Depth Anything). `U`, `N`, `R` là các tín hiệu
riêng; diversity là bước tinh chỉnh cả batch. Run, checkpoint tiến trình và
quyết định review được lưu qua SQLite và artifact store cục bộ.

## Những phần quan trọng cần giữ trên GitHub

| Thành phần | Vai trò và lý do cần giữ |
| --- | --- |
| `src/fleet_miner/domain/`, `config.py`, `local_uri.py` | Mô hình dữ liệu, định danh, hợp đồng và cấu hình dùng chung. |
| `src/fleet_miner/data/` | **Source xử lý dữ liệu**: adapter, indexer, manifest, bộ đọc annotation; đây không phải thư mục chứa dataset. |
| `src/fleet_miner/inference/`, `model_recipes/` | Adapter inference, quality, embedding và cấu hình kiến trúc mô hình; không kèm trọng số. |
| `src/fleet_miner/scoring/`, `selection/` | Thuật toán U/N/R, normalization, temporal filtering, dedup, diversity và Top-K; phần cốt lõi của dự án. |
| `src/fleet_miner/application/`, `storage/`, `api/` | Điều phối pipeline, preflight, retry, persistence, review, labeling và hợp đồng FastAPI. Giữ cả `storage/schema.sql`. |
| `src/fleet_miner/evaluation/` | Phân tích/đánh giá, baseline, metric, calibration, báo cáo và visualization. |
| `frontend/src/` cùng cấu hình frontend | Toàn bộ giao diện React/TypeScript, API client, type, CSS và test; giữ `package-lock.json` để cài dependency nhất quán. |
| `scripts/` | Chuẩn bị dataset/checkpoint, chuyển nhãn nuScenes, benchmark, profiling, preflight và thu thập/kiểm tra evidence. Giữ script, bỏ kết quả sinh ra. |
| `configs/datasets/`, `schemas/` | Profile YAML và JSON Schema để tái lập cách đọc dữ liệu; chỉ chứa cấu hình, không có dữ liệu nguồn. |
| `tests/`, `tests/reference/` | Test unit/integration/contract và reference kiểm tra tính đúng của thuật toán; fixture JSON nhỏ là định nghĩa hợp đồng giả lập, không phải dataset thật. |
| `requirements.txt`, `pyproject.toml`, `.env.example`, `fleet_miner/` | Dependency, cấu hình công cụ, biến môi trường mẫu và shim import source. |
| `Dockerfile`, `docker-compose.yml`, `frontend/Dockerfile`, `packaging/`, `.github/`, `Makefile` | Source build/triển khai và CI; giữ `.cs`, `.csproj`, `.ps1`, `.bat`, bỏ `.exe` và gói portable đã build. |
| `docs/`, `reports/README.md`, `eval/results/report.md` | Kiến trúc, quyết định kỹ thuật, hướng dẫn triển khai và chính sách evidence; chỉ giữ báo cáo nhỏ đã loại dữ liệu thật/thông tin riêng. |

`JOURNAL.md`, `WORKLOG.md`, `presentation/`, tài liệu cohort trong `docs/guide/`
và `README_boilerplate.md` là tài liệu bổ trợ, không bắt buộc để chạy ứng dụng.
Có thể lưu trữ riêng sau khi hoàn tất bàn giao; hiện giữ lại để bảo toàn lịch sử
và quy trình của nhóm.

## Dataset — nguồn tải chính thức

Các link sau là nguồn của nhà phát hành, không phải bản sao dataset trong GitHub.
Đăng nhập/chấp nhận điều khoản nếu nhà phát hành yêu cầu.

| Dataset | Link chính thức | Profile trong dự án | Cách chuẩn bị |
| --- | --- | --- | --- |
| nuScenes Mini | [nuScenes / Download](https://www.nuscenes.org/nuscenes#download) | [`nuscenes_mini.yaml`](configs/datasets/nuscenes_mini.yaml) | Chọn `v1.0-mini`; đặt `samples/`, `sweeps/`, `maps/`, `v1.0-mini/` dưới cùng root. Profile mặc định dùng `CAM_FRONT`. |
| BDD100K | [Hướng dẫn tải của BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/download.rst), [kho dữ liệu được tài liệu chính thức dẫn tới](https://dl.cv.ethz.ch/bdd100k/data/) | [`bdd100k.yaml`](configs/datasets/bdd100k.yaml) | Profile có sẵn đọc `images/100k/train`; annotation/segmentation cần chuẩn bị theo task. |
| Waymo Open Dataset | [Waymo / Download](https://waymo.com/open/download/) | [`waymo_open.yaml`](configs/datasets/waymo_open.yaml) | Adapter hiện đọc **Perception TFRecord (v1)**, camera `FRONT`; bản modular Parquet v2 không dùng trực tiếp với profile này. |
| KITTI Depth | [KITTI / Depth Prediction](https://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_prediction) | [`kitti_depth.yaml`](configs/datasets/kitti_depth.yaml) | Profile đánh giá cần cặp RGB `images/` và depth PNG `ground_truth/` có đường dẫn tương đối tương ứng; cần sắp xếp dữ liệu tải về theo profile. |

Các bộ local như `nuscenes_cam_back_*`, `reference_cam`, `data segmen*`,
`fleet_miner_e2e` và `*_smoke` là các tập con/bản chuẩn bị trên máy. Link chính
thức cung cấp dữ liệu gốc, **không tái tạo tự động chính xác các tập local này**.
Muốn tái lập một thí nghiệm cần ghi lại split, camera, danh sách frame, seed,
cách sinh nhãn và phiên bản nguồn. Có script chuyển annotation nuScenes sang
YOLO: [`convert_nuscenes_to_yolo_labels.py`](scripts/convert_nuscenes_to_yolo_labels.py).

### Bố trí dữ liệu trên máy

```text
Fleet-Miner/
├── configs/datasets/        # Cấu hình mẫu được commit
├── schemas/                # Hợp đồng được commit
├── data/                   # Không commit
│   ├── nuscenes/
│   ├── bdd100k/
│   ├── waymo/
│   └── kitti_depth/
├── models/                 # Không commit: checkpoint
├── calibration/            # Không commit: profile sinh từ model/dataset
├── artifacts/              # Không commit: manifest index, score, export
└── runtime/                # Không commit: runtime dùng cho Docker/portable
```

Profile dùng biến môi trường để xác định root. Ví dụ trên macOS/Linux, chạy từ
root repository:

```bash
export NUSCENES_ROOT="$PWD/data/nuscenes"
export BDD100K_ROOT="$PWD/data/bdd100k"
export WAYMO_ROOT="$PWD/data/waymo"
export KITTI_DEPTH_ROOT="$PWD/data/kitti_depth"

mkdir -p artifacts
python scripts/prepare_dataset.py \
  --config configs/datasets/nuscenes_mini.yaml \
  --check-paths --index \
  --output-manifest artifacts/nuscenes-mini.manifest.json
```

Thay profile tương ứng khi dùng dataset khác. Backend phải truy cập được đường
dẫn thật; đường dẫn trong trình duyệt không tự upload dữ liệu lên server.
Dataset tự tạo có thể dùng [`custom_dataset.template.yaml`](configs/datasets/custom_dataset.template.yaml)
và [`dataset_manifest.schema.json`](schemas/dataset_manifest.schema.json).

## Cài đặt và chạy

Khuyến nghị Python 3.11 và Node.js/npm tương thích với Vite trong lockfile.
`requirements.txt` hiện pin PyTorch CUDA 13.0 cho môi trường NVIDIA được hỗ trợ.
Máy macOS cần bộ PyTorch phù hợp nền tảng; lệnh cài nguyên requirements có thể
không dùng được. Trên môi trường đã cài wheel CUDA phù hợp, `DEVICE=auto` chọn
CUDA nếu khả dụng, nếu không dùng CPU.

```bash
git clone https://github.com/Luf123B57t/Fleet-Miner.git
cd Fleet-Miner

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Chỉnh `.env` với đường dẫn dataset, artifact, database, calibration và checkpoint
OpenCLIP cục bộ. Không commit `.env` hay token tích hợp labeling.

```dotenv
DATA_DIR=./data
ARTIFACT_DIR=./artifacts
DATABASE_URL=sqlite:///./data/fleet_miner.db
CALIBRATION_DIR=./calibration
EMBEDDING_CHECKPOINT_REF=/absolute/path/to/ViT-B-32-openclip-state-dict.pth
EMBEDDING_BATCH_SIZE=32
DEVICE=auto
```

Chuẩn hóa checkpoint OpenCLIP đã tải riêng nếu cần:

```bash
python scripts/prepare_openclip_checkpoint.py \
  --input models/open_clip_original.pt \
  --output models/open_clip.pth
```

Calibration phụ thuộc model/dataset, cần tạo hoặc cấp riêng cho môi trường chạy.
Không coi calibration cũ trên máy khác là cấu hình mặc định có thể tái sử dụng.
Service không tự tải checkpoint production. `EMBEDDING_BATCH_SIZE=32` chỉ điều
khiển OpenCLIP; YOLO giữ physical batch size `1` để bảo toàn pre-NMS/LIUS.

Chạy backend:

```bash
python -m uvicorn fleet_miner.api.main:app --reload --host 127.0.0.1 --port 8000
```

Terminal khác chạy frontend:

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

Mở `http://127.0.0.1:5173`. Vite proxy `/api` tới backend; OpenAPI ở
`http://127.0.0.1:8000/docs`, health check ở `/api/health`.
Flow chính: đăng ký dataset → chọn task/model/checkpoint → Known Reference nếu
cần novelty → strategy và Top-K → preflight → chạy → review/export.

### Docker và portable

Docker Compose mount dữ liệu dưới `runtime/`: đặt dataset trong `runtime/data/`,
checkpoint trong `runtime/models/`, calibration trong `runtime/calibration/`.
Giá trị `EMBEDDING_CHECKPOINT_REF` phải là đường dẫn **trong container**, ví dụ
`/runtime/models/open_clip.pth`.

```bash
docker compose up -d --build
# Giao diện: http://localhost:8080
# Health: http://localhost:8080/api/health
docker compose down
```

Source đóng gói Windows nằm trong `packaging/`; xem
[hướng dẫn portable](docs/deployment/windows-portable.md). Không commit runtime
portable, wheelhouse, checkpoint, `.exe` hoặc file ZIP đã build.

## Kiểm tra trước khi đẩy GitHub

```bash
python scripts/check_source_only.py
python -m ruff check src/ tests/
python -m pytest tests/ -q
cd frontend
npm test
npm run build
```

`check_source_only.py` kiểm tra **Git index**, gồm file đã stage: chặn thư mục
dataset/runtime, checkpoint, bảng dữ liệu, archive, database, media ngoài tài
liệu, `.env` và file lớn hơn 5 MiB. CI chạy kiểm tra này trên mọi push/PR.
Giữ fixture JSON giả lập và hình minh họa tài liệu; không đưa ảnh/nhãn thật vào
fixture hoặc nhúng dataset trong file JSON/source để vượt kiểm tra.
Kiểm tra theo tên/định dạng không thay thế việc đọc `git diff --cached` trước
khi commit.

`.gitignore` không gỡ file đã từng được Git theo dõi. Với file local đã track,
dùng `git rm --cached -- <file>` để bỏ khỏi index mà vẫn giữ bản trên máy.
Nếu dữ liệu từng được commit, chỉ gỡ khỏi index không xóa được dữ liệu đó trong
lịch sử Git. Repository Fleet-Miner này được xuất bản từ snapshot source bằng
một commit gốc mới, không mang theo lịch sử của repository P-221 cũ. Repository
và các nhánh cũ được giữ nguyên.

## Tài liệu kỹ thuật

- [Kiến trúc](docs/architecture.md)
- [Audit ngữ nghĩa các tối ưu](docs/performance/optimization-audit.md)
- [Lịch sử tối ưu và phân tích hiệu năng](docs/performance/optimization-history.md)
- [Chính sách evidence/báo cáo](reports/README.md)
- [Windows portable deployment](docs/deployment/windows-portable.md)
