# CV Theft Detection - Backend

FastAPI-based backend for multi-camera theft detection using RT-DETR, ByteTrack, and OSNet.

## Architecture

This is the **API-only backend** that handles:
- Multi-camera RTSP ingest
- Real-time object detection, tracking, and re-identification
- Event generation (pick, return, theft risk)
- MJPEG and WebRTC video streaming
- PostgreSQL ledger & Redis state management

The **frontend** (Next.js) lives in `../frontend/` and calls these APIs.

## Quick Start

1. **Install Python dependencies:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Start Docker services (Postgres + Redis):**
   ```powershell
   cd docker
   docker-compose up -d
   ```

3. **Configure cameras:**
   Copy `configs/site.sample.yaml` to `configs/site.yaml` and fill in your RTSP URLs.

4. **Run the API server:**
   ```powershell
   uvicorn services.api.main:app --reload --host 0.0.0.0 --port 8000
   ```

## API Endpoints

### Cameras
- `GET /cameras/status` - Camera stats (frames, timestamps)
- `GET /cameras/{camera_id}/mjpeg` - MJPEG video stream

### Events
- `GET /events/recent?limit=200` - Recent events (JSON)
- `GET /events/stream` - Server-Sent Events stream (real-time)

### Health
- `GET /health` - Health check

## Model & Component Mapping

| **Task**                     | **Model/Library**       | **Role**                                                                 |
|------------------------------|-------------------------|--------------------------------------------------------------------------|
| **Detection (people+products)** | RT-DETR (Apache-2.0)    | Detect bounding boxes in each frame                                      |
| **Tracking (stable IDs)**       | ByteTrack (MIT)         | Assign consistent IDs to detections across frames (per camera)           |
| **Re-Identification**           | FastReID + OSNet (MIT)  | Link person IDs across cameras (global person IDs)                       |
| **Segmentation (optional)**     | SAM 2 (Apache-2.0)      | Refine product masks, improve occlusion handling                         |
| **Hand signals (optional)**     | MediaPipe Hands (Apache-2.0) | Confirm pick/put events via hand proximity                          |
| **Event logic**                 | Rule-based state machine| Detect pick/return/cart/theft patterns from tracks & ROIs                |
| **Video ingest**                | GStreamer / OpenCV / PyAV | Decode RTSP streams from IP cameras                                    |
| **Inference runtime**           | TensorRT / ONNX Runtime | Run models on GPU (NVIDIA RTX 3060 Ti)                                   |
| **Backend API**                 | FastAPI                 | REST + SSE endpoints for events & video                                  |
| **Storage**                     | PostgreSQL + Redis      | Event ledger + real-time state                                           |
| **Streaming**                   | WebRTC (aiortc) + MJPEG | Low-latency video for browser viewing                                    |

## RTSP Configuration (Dahua DVR)

Your Dahua DVR RTSP URLs follow this format:
```
rtsp://username:password@IP:554/cam/realmonitor?channel=X&subtype=Y
```

- **`subtype=0`**: Main stream (higher resolution, more bandwidth)
- **`subtype=1`**: Substream (lower resolution, less bandwidth) - may not work on all channels

Example (for channels 1, 4, 7):
```yaml
cameras:
  - id: ch_1
    url: rtsp://cv_affan:affan12345678@192.168.100.8:554/cam/realmonitor?channel=1&subtype=0
  - id: ch_4
    url: rtsp://cv_affan:affan12345678@192.168.100.8:554/cam/realmonitor?channel=4&subtype=0
  - id: ch_7
    url: rtsp://cv_affan:affan12345678@192.168.100.8:554/cam/realmonitor?channel=7&subtype=0
```

## Windows N Edition Workaround

If you hit `ImportError: DLL load failed while importing cv2` on Windows N:
- The system automatically falls back to **PyAV (FFmpeg)** for RTSP ingest
- No manual intervention needed; just ensure `av` is in `requirements.txt`

## Remote Access (Tailscale)

For secure remote access without exposing your backend to the public internet:

**Quick Setup:**
1. Install Tailscale: https://tailscale.com/download/windows
2. Get your Tailscale IP: `tailscale ip -4` (e.g., `100.x.x.x`)
3. Update Vercel env var: `NEXT_PUBLIC_API_BASE_URL=http://100.x.x.x:8000`
4. Install Tailscale on admin devices with the same account

📖 **Full guide**: See [`../docs/TAILSCALE_SETUP.md`](../docs/TAILSCALE_SETUP.md)

## Deployment

For production:
- Use **TensorRT** for inference (much faster than ONNX Runtime)
- Run backend on your PC with the RTX 3060 Ti
- Use **Tailscale VPN** for remote admin access (secure, no public exposure)
- Deploy the Next.js frontend to Vercel or a Node.js host

## Next Steps

- [ ] Download/convert RT-DETR and OSNet models
- [ ] Add WebRTC support (find aiortc version compatible with av==12.3.0)
- [ ] Integrate SAM 2 for product segmentation (on-demand)
- [ ] Add MediaPipe Hands for interaction confirmation
- [ ] Convert models to TensorRT for production speed
