# cv-theft-detection (reusable CV tracking platform)

This repo is a **reusable multi-camera CV pipeline** (ingest → detect → track → ReID → events) with **theft detection** implemented as the first app plugin.

Target MVP hardware: **single NVIDIA RTX 3060 Ti**, **2–4 RTSP cameras**, ~**10 FPS** processing per camera, **1–3s** alert latency.

## What you get (MVP)
- Multi-camera ingest from RTSP (OpenCV backend for MVP)
- Detector wrapper (RT-DETR via TensorRT or ONNX Runtime CUDA)
- Tracker wrapper (ByteTrack)
- Person ReID wrapper (OSNet/FastReID-style embedding model, ONNX)
- Rule-based event engine
- Theft app plugin: pick/return/cart ledger + simple risk scoring
- FastAPI service: health, camera status, events stream, ledger queries, config CRUD
- Postgres + Redis via Docker Compose

## Repo layout
- `apps/theft_detection/`: theft-specific rules + configs
- `core/ingest/`: RTSP ingest + frame sampling/backpressure
- `core/vision/`: detector/tracker/reid interfaces + impls
- `core/events/`: event engine + plugin wiring
- `core/storage/`: Postgres/Redis adapters + schema bootstrap
- `services/api/`: FastAPI service
- `configs/`: site/camera configuration (ROIs, zones, thresholds)
- `docker/`: docker-compose for dev services

## Quickstart (dev services)
1) Start Postgres + Redis:

```bash
docker compose -f docker/docker-compose.yml up -d
```

2) Create a Python venv and install deps:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

3) Run the API (no cameras required):

```bash
uvicorn services.api.main:app --reload --host 0.0.0.0 --port 8000
```

## GPU notes (3060 Ti)
- Preferred runtime:
  - **TensorRT FP16** for RT-DETR if you have an engine (`.engine`)
  - Otherwise **ONNX Runtime CUDA** (`onnxruntime-gpu`)
- This repo ships wrappers and config hooks, but **does not bundle model weights**.
  - You’ll configure model paths in `configs/site.sample.yaml` and point to local files.

## Configuration
- Copy the sample config and edit camera RTSP URLs + ROIs:

```bash
copy configs\\site.sample.yaml configs\\site.yaml
```

## License compatibility
The intended stack is compatible with commercial, closed-source deployments:
- RT-DETR (Apache-2.0)
- ByteTrack (MIT)
- SAM2 (Apache-2.0, optional)
- FastReID/OSNet common releases (MIT/Apache, verify chosen weights)
- MediaPipe Hands (Apache-2.0, optional)


