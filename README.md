# cv-theft-detection (reusable CV tracking platform)

This repo is a **reusable multi-camera CV pipeline** (ingest → detect → track → ReID → events) with **theft detection** implemented as the first app plugin.

Target MVP hardware: **single NVIDIA RTX 3060 Ti**, **2–4 RTSP cameras**, ~**10 FPS** processing per camera, **1–3s** alert latency.

## Model/component map (what is used for what)
- **Ingest (RTSP decode)**
  - **Role**: connect to cameras/DVR/NVR streams and produce frames for inference.
  - **Implementation**: `core/ingest/rtsp.py`
    - Uses **OpenCV** if available
    - Falls back to **PyAV (FFmpeg)** on Windows N / missing Media Foundation

- **Detection (people + products)**
  - **Model**: **RT-DETR** (recommended, Apache-2.0)
  - **Role**: detect people and products per frame (crowded scenes).
  - **Implementation**: `core/vision/detectors/rtdetr.py`
    - Supports **TensorRT engine** (preferred) or **ONNX Runtime** (fallback)
    - If no model path is provided, runs in **NOOP mode** (returns no detections) so the system still boots

- **Tracking (stable IDs over time)**
  - **Algorithm**: **ByteTrack** (recommended, MIT)
  - **Role**: turn frame-by-frame detections into track IDs for each camera (“who/what moved where”).
  - **Implementation**: `core/vision/trackers/bytetrack.py`
    - MVP uses a **simple IOU-based tracker** with a ByteTrack-compatible interface
    - You can swap in the real ByteTrack later without changing the rest of the pipeline

- **Person Re-Identification (global person IDs across occlusion/cameras)**
  - **Model**: **OSNet / FastReID-style embedding model** (recommended)
  - **Role**: re-link a person after occlusion or across cameras (reduce ID switches).
  - **Implementation**: `core/vision/reid/osnet.py`
    - Uses an **ONNX embedding model** and a cosine-similarity gallery
    - Output is `global_person_id` attached to tracks

- **Event engine (no paid “action model”)**
  - **Role**: convert tracks into explainable business events using rules/state machines.
  - **Implementation**: `core/events/engine.py` (plugin-based)

- **Theft detection app (first plugin)**
  - **Role**: generate events like pick/return/exit-risk.
  - **Implementation**: `apps/theft_detection/rules.py`
    - **Pick**: product leaves shelf ROI + person nearby
    - **Return**: product re-enters shelf ROI
    - **Exit risk**: person enters exit ROI while cart is non-empty

- **Optional accuracy boosters (not wired yet)**
  - **SAM2 (mask refinement)**: refine product masks / occlusion handling / labeling speed
  - **MediaPipe Hands**: confirm pick/put via hand proximity + overlap
  - Hooks exist as stubs in `core/runtime/escalation.py`

## What is implemented vs what you need to provide
- **You provide**:
  - RTSP URLs (DVR/NVR/camera)
  - Detector weights (TensorRT `.engine` or detector ONNX) and ReID ONNX weights
  - ROI polygons for shelves/exits (in config)
- **Repo implements**:
  - Ingest + pipeline wiring + APIs + rules engine + theft plugin
  - Graceful fallbacks for Windows N (PyAV) and missing models (NOOP detector)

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

## RTSP: getting URLs (Dahua DVR/NVR common case)
From your photos, you have a **Dahua DVR/XVR**. RTSP usually comes from the **DVR**, one stream per channel:

- **Substream (recommended first)**:
  - `rtsp://USER:PASS@DVR_IP:554/cam/realmonitor?channel=1&subtype=1`
- **Main stream**:
  - `rtsp://USER:PASS@DVR_IP:554/cam/realmonitor?channel=1&subtype=0`

Change `channel=1` to `2`, `3`, etc for each camera input.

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


