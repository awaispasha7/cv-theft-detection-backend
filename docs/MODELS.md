# Model Setup Guide

This guide helps you download, prepare, and configure the CV models for the theft detection system.

## Quick Start (Recommended for MVP)

The fastest way to get started is using pre-trained ONNX models:

### Option 1: Use YOLO11 (Easiest)

YOLO11 has excellent ONNX export support and works well for person+object detection:

```bash
# Install ultralytics
pip install ultralytics

# Export YOLO11 to ONNX
python -c "from ultralytics import YOLO; model = YOLO('yolo11n.pt'); model.export(format='onnx')"

# Move to models directory
mv yolo11n.onnx backend/models/
```

Then update `configs/site.yaml`:
```yaml
detector:
  onnx_path: models/yolo11n.onnx
  classes:
    person: 0  # COCO class ID for person
    product: [39, 40, 41, 42, 43, 44, 45, 46, 47]  # Various objects (bottle, cup, fork, etc.)
```

### Option 2: Use RT-DETR from Hugging Face

RT-DETR is more accurate but requires more setup:

```bash
# Install dependencies
pip install torch transformers

# Download and convert
python scripts/download_rtdetr.py
```

## Detailed Model Setup

### 1. RT-DETR (Object Detection)

**Purpose:** Detect people and products in camera frames

**Pre-trained options:**
- **COCO (80 classes):** Good for MVP, includes "person" class
- **Custom trained:** Best accuracy, requires your labeled data

**Steps:**

#### A. Download pre-trained model

```bash
# Using Hugging Face
from transformers import RTDetrForObjectDetection
import torch

model = RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd_6x_coco")
model.eval()

# Export to ONNX
dummy_input = torch.randn(1, 3, 640, 640)
torch.onnx.export(
    model,
    dummy_input,
    "backend/models/rtdetr_r50vd_6x_coco.onnx",
    opset_version=16
)
```

#### B. Or convert from PyTorch checkpoint

```bash
python scripts/convert_to_onnx.py \
    --model rtdetr \
    --checkpoint path/to/rtdetr_checkpoint.pth \
    --output backend/models/rtdetr.onnx
```

#### C. Configure in site.yaml

```yaml
detector:
  onnx_path: models/rtdetr_r50vd_6x_coco.onnx
  engine_path: null  # Leave null for ONNX, set for TensorRT
  conf_threshold: 0.5
  iou_threshold: 0.5
  classes:
    person: 0  # COCO person class
    product: [39, 40, 41]  # Example: bottle, cup, wine glass
```

### 2. OSNet (Person Re-Identification)

**Purpose:** Track the same person across different cameras

**Pre-trained options:**
- **Market1501:** General person ReID
- **MSMT17:** More robust across different scenes

**Steps:**

#### A. Download from FastReID

```bash
# Clone FastReID
git clone https://github.com/JDAI-CV/fast-reid.git
cd fast-reid

# Download OSNet x1.0
wget https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/market_osnet_x1_0.pth

# Convert to ONNX
python tools/deploy/onnx_export.py \
    --config-file configs/Market1501/bagtricks_R50.yml \
    --name osnet_x1_0 \
    --output ../backend/models/ \
    --opts MODEL.WEIGHTS market_osnet_x1_0.pth
```

#### B. Or use torchreid

```bash
pip install torchreid

python scripts/convert_to_onnx.py \
    --model osnet \
    --checkpoint path/to/osnet_x1_0.pth \
    --output backend/models/osnet_x1_0.onnx
```

#### C. Configure in site.yaml

```yaml
reid:
  onnx_path: models/osnet_x1_0.onnx
  engine_path: null  # Leave null for ONNX, set for TensorRT
  input_size: [256, 128]  # height, width
  similarity_threshold: 0.7
```

## Model Directory Structure

After setup, your `backend/models/` directory should look like:

```
backend/models/
├── rtdetr_r50vd_6x_coco.onnx  (~100 MB)
└── osnet_x1_0.onnx            (~2-5 MB)
```

## Testing Your Models

### 1. Run the model downloader script

```bash
cd backend
python scripts/download_models.py
```

### 2. Test detection API

```bash
# Start backend
cd backend
.\venv\Scripts\Activate.ps1
python -m uvicorn services.api.main:app --host 0.0.0.0 --port 8000

# Check status
curl -H "Authorization: Bearer $TOKEN" http://localhost:8000/cameras/status
```

### 3. View live detections

Open `http://localhost:3000/cameras` in your browser. If models are loaded correctly, you should see:
- Bounding boxes around detected people
- Person IDs tracked over time
- ReID linking same person across cameras

## TensorRT Optimization (Optional)

Once ONNX models are working, convert to TensorRT for 2-5x speedup on NVIDIA GPUs:

### Prerequisites
```bash
# Install TensorRT (requires CUDA)
pip install tensorrt
```

### Convert RT-DETR to TensorRT

```bash
trtexec \
    --onnx=backend/models/rtdetr_r50vd_6x_coco.onnx \
    --saveEngine=backend/models/rtdetr_r50vd_6x_coco.engine \
    --fp16  # Enable FP16 precision
```

### Convert OSNet to TensorRT

```bash
trtexec \
    --onnx=backend/models/osnet_x1_0.onnx \
    --saveEngine=backend/models/osnet_x1_0.engine \
    --fp16
```

### Update site.yaml

```yaml
detector:
  engine_path: models/rtdetr_r50vd_6x_coco.engine  # Use TensorRT
  onnx_path: models/rtdetr_r50vd_6x_coco.onnx      # Fallback

reid:
  engine_path: models/osnet_x1_0.engine
  onnx_path: models/osnet_x1_0.onnx
```

## Training Custom Models (Advanced)

For best accuracy on your specific products, train custom models:

### 1. Label your data

Use [Label Studio](https://labelstud.io/) or [CVAT](https://www.cvat.ai/):
- Collect 500-1000 images from your cameras
- Label people and your specific products
- Export in COCO format

### 2. Train RT-DETR

```bash
# Clone RT-DETR repo
git clone https://github.com/lyuwenyu/RT-DETR.git
cd RT-DETR

# Train on your data
python tools/train.py \
    -c configs/rtdetr/rtdetr_r50vd_6x_coco.yml \
    --data /path/to/your/dataset.yaml \
    --epochs 100
```

### 3. Export to ONNX

```bash
python tools/export_onnx.py \
    --config configs/rtdetr/rtdetr_r50vd_6x_coco.yml \
    --resume output/rtdetr_r50vd/best.pth \
    --file-name ../backend/models/rtdetr_custom.onnx
```

## Troubleshooting

### "Model file not found"
- Check `configs/site.yaml` paths are relative to `backend/` directory
- Ensure models are in `backend/models/` not root `models/`

### "ONNX Runtime error"
- Verify ONNX opset version: `python -c "import onnx; print(onnx.version.version)"`
- Try re-exporting with `opset_version=16`

### "TensorRT build failed"
- Ensure CUDA is installed: `nvidia-smi`
- Check TensorRT version matches CUDA: `pip show tensorrt`

### "Low FPS / High latency"
- Enable TensorRT engines (see above)
- Reduce input resolution in `site.yaml`
- Skip frames: adjust `target_fps` in `runtime` config

## Quick Links

- [RT-DETR GitHub](https://github.com/lyuwenyu/RT-DETR)
- [FastReID GitHub](https://github.com/JDAI-CV/fast-reid)
- [ONNX Runtime](https://onnxruntime.ai/)
- [TensorRT Documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
- [YOLO11 Ultralytics](https://github.com/ultralytics/ultralytics)

## Next Steps

After models are set up:
1. ✅ Test with live cameras (`/cameras` page)
2. ✅ Verify detections in event stream (`/events` page)
3. ✅ Tune confidence thresholds in `site.yaml`
4. ✅ Add theft detection rules in `apps/theft_detection/rules.py`
5. ✅ Optimize with TensorRT for production

