# CV Theft Detection - Project Status

**Last Updated:** 2026-01-28

## ✅ Completed Components

### 1. Core Infrastructure
- [x] Backend FastAPI application
- [x] Frontend Next.js application
- [x] Multi-camera RTSP ingest (3 cameras: ch_1, ch_4, ch_7)
- [x] PyAV fallback for Windows N edition (no Media Feature Pack needed)
- [x] MJPEG video streaming
- [x] Server-Sent Events (SSE) for real-time event streams
- [x] Camera wall UI with click-to-swap functionality
- [x] Stats panel with live camera metrics

### 2. Deployment & Networking
- [x] Tailscale VPN setup for secure remote access
- [x] Frontend deployed to Vercel (`cv-theft-detection.vercel.app`)
- [x] CORS configuration for Tailscale + Vercel
- [x] Backend running on local PC (Windows 11, RTX 3060 Ti)
- [x] HTTPS access via Tailscale Serve (`fawaz.tail9cd799.ts.net`)

### 3. CV Models
- [x] **YOLO11n ONNX** (10.2 MB) - Object detection for people + products
  - Path: `models/yolo11n.onnx`
  - Detects 80 COCO classes including person, bottle, cup, etc.
  - Configured in `configs/site.yaml`
  
- [x] **OSNet dummy model** (0.01 MB) - Person re-identification placeholder
  - Path: `models/osnet_x1_0.onnx`
  - ⚠️ **Note:** This is a dummy model for testing pipeline structure only
  - ⚠️ **Action needed:** Replace with real trained OSNet for production

### 4. Configuration
- [x] `configs/site.yaml` configured with:
  - Dahua DVR RTSP URLs (channels 1, 4, 7)
  - YOLO11 detector settings
  - OSNet reid settings
  - Camera topologies and neighbor relationships

### 5. Documentation
- [x] README with architecture overview
- [x] Tailscale setup guide (`docs/TAILSCALE_SETUP.md`)
- [x] Model setup guide (`docs/MODELS.md`)
- [x] Quick reference guide
- [x] Scripts for model downloading and conversion

## 🟡 Partially Implemented

### 1. CV Pipeline
- ✅ Video ingest working
- ✅ Model loading infrastructure in place
- ⚠️ **Detection not yet running** - needs integration testing
- ⚠️ **Tracking not yet active** - ByteTrack configured but not tested
- ⚠️ **ReID not yet functional** - dummy model in place

### 2. Event Engine
- ✅ Event stream infrastructure working
- ✅ Theft detection rules defined in code
- ⚠️ **Not triggered yet** - waiting for active CV pipeline

## ⏳ Pending Tasks

### High Priority

#### 1. Enable Active Detection
**Current Status:** MJPEG streams working, but no bounding boxes visible  
**Needed:**
- Verify YOLO11 detector is being called on camera frames
- Check if detections are being drawn on MJPEG frames
- Debug why detection pipeline might not be running

#### 2. Replace OSNet Dummy Model
**Current Status:** Using 0.01 MB dummy model with random weights  
**Needed:**
- Download real OSNet x1.0 model from FastReID or torchreid
- Options:
  - FastReID: https://github.com/JDAI-CV/fast-reid
  - Torchreid: https://github.com/KaiyangZhou/deep-person-reid
- Convert to ONNX if necessary (scripts provided)
- Test person re-identification across cameras

#### 3. Test Theft Detection Events
**Current Status:** Event stream UI works, but no events generated yet  
**Needed:**
- Verify detection → tracking → event generation pipeline
- Test pick/return/cart logic
- Tune confidence thresholds in `configs/site.yaml`

### Medium Priority (Performance Optimization)

#### 4. TensorRT Conversion
**Goal:** 2-5x inference speedup on RTX 3060 Ti  
**Models to convert:**
- YOLO11n: `models/yolo11n.onnx` → `models/yolo11n.engine`
- OSNet: `models/osnet_x1_0.onnx` → `models/osnet_x1_0.engine`

**Command:**
```bash
trtexec --onnx=models/yolo11n.onnx --saveEngine=models/yolo11n.engine --fp16
```

**Prerequisites:**
- CUDA Toolkit
- TensorRT installed
- Update `configs/site.yaml` to use `.engine` paths

#### 5. WebRTC Streaming
**Goal:** Lower latency video for remote monitoring  
**Current Status:** MJPEG works but has 1-3s latency  
**Needed:**
- Fix `aiortc` compatibility with `av==12.3.0`
- Implement WebRTC signaling in FastAPI
- Add WebRTC viewer in Next.js frontend
- Fallback to MJPEG for unsupported browsers

### Low Priority (Advanced Features)

#### 6. SAM 2 Integration
**Purpose:** Segment products for better occlusion handling  
**Use Case:** Refine product masks when multiple items overlap  
**Status:** Module placeholder exists, not yet integrated

#### 7. MediaPipe Hands
**Purpose:** Detect hand-product interactions for higher pick/put accuracy  
**Use Case:** Confirm a "pick" event when hand overlaps product  
**Status:** Module placeholder exists, not yet integrated

#### 8. Custom Model Training
**Purpose:** Detect your specific products (not just COCO classes)  
**Benefit:** Higher accuracy for your store's inventory  
**Process:**
1. Label 500-1000 images of your products
2. Train RT-DETR or YOLO11 on your dataset
3. Export to ONNX
4. Replace `models/yolo11n.onnx`

## 🚀 Quick Testing Guide

### 1. Start Backend (Already Running)
```powershell
cd C:\Gspec\cv-theft-detection\backend
.\venv\Scripts\Activate.ps1
python -m uvicorn services.api.main:app --host 0.0.0.0 --port 8000
```

### 2. Access Frontend
- **Local:** http://localhost:3000/cameras
- **Remote (Tailscale):** https://cv-theft-detection.vercel.app
  - Set `NEXT_PUBLIC_API_BASE_URL=https://fawaz.tail9cd799.ts.net` in Vercel

### 3. Check Camera Streams
- Open camera wall page
- You should see 3 live camera feeds
- Check stats panel for frame counts

### 4. Monitor Events
- Navigate to `/events` page
- Should see "Connected to event stream" message
- Events will appear here once detection is active

### 5. Test Detection (Debug)
```bash
# Check if detector is loaded (no key needed)
curl http://localhost:8000/health

# Every other call needs the API key (README "Security"): env API_TOKEN or data/api_token.txt
TOKEN=$(cat data/api_token.txt)

# Check camera status
curl -H "Authorization: Bearer $TOKEN" http://localhost:8000/cameras/status

# Check recent events
curl -H "Authorization: Bearer $TOKEN" http://localhost:8000/events/recent
```

## 📊 Performance Targets

### Current (ONNX Runtime, CPU fallback)
- **FPS:** ~5-7 FPS per camera (CPU-bound)
- **Latency:** 1-3 seconds (MJPEG)
- **GPU Utilization:** Low (models not on GPU yet)

### Target (TensorRT + GPU)
- **FPS:** 10+ FPS per camera
- **Latency:** <1 second (WebRTC)
- **GPU Utilization:** 60-80% (RTX 3060 Ti)

## 🐛 Known Issues

1. **Windows N Edition:** OpenCV cv2 import fails without Media Feature Pack
   - **Fix:** Using PyAV fallback for RTSP ingest
   - **Fix:** Using Pillow for image resizing in ReID

2. **Uvicorn --reload on Windows:** Orphaned processes on port 8000
   - **Fix:** Run without `--reload` flag in production
   - **Fix:** Force kill processes before restart

3. **OSNet Model:** Dummy model with random weights
   - **Impact:** Person ReID won't work correctly
   - **Fix:** Download real trained model (see docs/MODELS.md)

4. **Mixed Content (HTTPS/HTTP):** Vercel frontend blocked by browser
   - **Fix:** Use `tailscale serve https` on backend
   - **Fix:** Set `NEXT_PUBLIC_API_BASE_URL` to Tailscale HTTPS URL

## 📝 Configuration Files

### Key Files to Edit

1. **`backend/configs/site.yaml`**
   - Camera RTSP URLs
   - Model paths
   - Confidence thresholds
   - ROIs for shelves/exits

2. **Vercel Environment Variables**
   - `NEXT_PUBLIC_API_BASE_URL`: Backend URL (Tailscale HTTPS)

3. **`backend/requirements.txt`**
   - Python dependencies
   - Updated for Windows N compatibility

## 🔗 Important Links

- **Vercel Frontend:** https://cv-theft-detection.vercel.app
- **Backend (Tailscale HTTPS):** https://fawaz.tail9cd799.ts.net
- **Backend (Local):** http://localhost:8000
- **API Docs:** turned off (`/docs`, `/redoc` and `/openapi.json` are disabled since the API key was added)

---

## Next Immediate Steps

1. **Verify detection is running:**
   ```bash
   # Check if bounding boxes appear on MJPEG streams
   # Open http://localhost:3000/cameras
   ```

2. **Replace OSNet model:**
   ```bash
   cd backend
   python scripts/setup_osnet.py
   ```

3. **Test event generation:**
   - Walk in front of camera
   - Pick up an object
   - Check `/events` page for events

4. **(Optional) Enable TensorRT:**
   ```bash
   # After ONNX models are working
   trtexec --onnx=models/yolo11n.onnx --saveEngine=models/yolo11n.engine --fp16
   ```

---

**Status:** ✅ MVP infrastructure complete, ready for CV pipeline testing!

