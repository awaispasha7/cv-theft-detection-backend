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

Do not write the password into the config file. Write `${DVR_USER}` / `${DVR_PASS}` and set those
environment variables before starting the backend (`rtsp_url` / `source` are expanded when the config loads):
```powershell
$env:DVR_USER = "<dvr user>"; $env:DVR_PASS = "<dvr password>"
```

This lasts for one PowerShell window only. If the backend must start by itself after a reboot, set the
variables for your Windows user instead, once, then start a new window:
```powershell
[Environment]::SetEnvironmentVariable('DVR_USER', '<dvr user>', 'User')
[Environment]::SetEnvironmentVariable('DVR_PASS', '<dvr password>', 'User')
```
If a variable is missing, `${DVR_PASS}` stays as plain text and the cameras fail to connect.

- **`subtype=0`**: Main stream (higher resolution, more bandwidth)
- **`subtype=1`**: Substream (lower resolution, less bandwidth) - may not work on all channels

Example (for channels 1, 4, 7):
```yaml
cameras:
  - id: ch_1
    rtsp_url: rtsp://${DVR_USER}:${DVR_PASS}@<DVR_IP>:554/cam/realmonitor?channel=1&subtype=0
  - id: ch_4
    rtsp_url: rtsp://${DVR_USER}:${DVR_PASS}@<DVR_IP>:554/cam/realmonitor?channel=4&subtype=0
  - id: ch_7
    rtsp_url: rtsp://${DVR_USER}:${DVR_PASS}@<DVR_IP>:554/cam/realmonitor?channel=7&subtype=0
```

## Security

- **API key.** Every endpoint except `/` and `/health` needs a key: `Authorization: Bearer <key>`, or
  `?token=<key>` on GET requests (for `<img>`, `<video>` and the event stream, which cannot send headers).
  Set `API_TOKEN` in the environment, or leave it unset: the backend then creates a random key in
  `data/api_token.txt` on first start and reuses it. Read the key from that file; it is never logged (the access log shows `token=***`).
  Type it once in the dashboard ("Access key"); the browser keeps it in local storage.
- Keep the API on the private network or Tailscale; do not expose it to the internet. Web-server access logs
  contain the `?token=` of image/video requests, so do not ship them elsewhere.
- `GET /config` shows camera passwords as `***`. `PUT /config` takes a JSON body `{"yaml": "<whole file>"}`,
  is refused (400, nothing written) when it is not a valid config or holds a `***` password.
- Postgres and Redis (`docker/docker-compose.yml`) listen on 127.0.0.1 only (also in `docker/docker-compose.override.yml`: Postgres on 5433, the test RTSP server on 8554). Set `POSTGRES_PASSWORD`
  (default `cv`) and put the same password in `storage.postgres_dsn`. That setting is not expanded from variables, so the password is written in clear text in the config file: keep the file private.
- **Change the DVR password.** An earlier version of this README held the real DVR user, password and LAN
  address; they are in this repository's git history (commit `89dcd12`). Removing them from the file does not
  remove them from history, so change the password on the DVR.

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
