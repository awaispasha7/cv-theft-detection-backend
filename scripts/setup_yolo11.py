#!/usr/bin/env python3
"""
Quick setup script to download and export YOLO11 model for object detection.

This is the easiest way to get started with the CV pipeline.
"""

import sys
from pathlib import Path

# Add backend to path
BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

MODELS_DIR = BACKEND_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

def main():
    print("=" * 70)
    print("YOLO11 Model Setup (Easiest Path)")
    print("=" * 70)
    print()
    
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not installed.")
        print("\nInstalling ultralytics...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics"])
        from ultralytics import YOLO
    
    print("Step 1: Downloading YOLO11n (nano) model...")
    print("  This is the smallest YOLO11 model, perfect for real-time processing")
    print()
    
    # Download and load YOLO11n
    model = YOLO('yolo11n.pt')
    
    print("\nStep 2: Exporting to ONNX format...")
    onnx_path = MODELS_DIR / "yolo11n.onnx"
    
    # Export to ONNX
    model.export(format='onnx', simplify=True)
    
    # Move to models directory
    import shutil
    default_onnx = Path("yolo11n.onnx")
    if default_onnx.exists():
        shutil.move(str(default_onnx), str(onnx_path))
        print(f"\nSUCCESS: Model exported to {onnx_path}")
        print(f"  File size: {onnx_path.stat().st_size / (1024**2):.1f} MB")
    else:
        print(f"\nWARNING: Could not find exported ONNX file at {default_onnx}")
        print("  The model may have been exported to a different location.")
        print("  Please manually move yolo11n.onnx to backend/models/")
        return 1
    
    print()
    print("=" * 70)
    print("Configuration Update Required")
    print("=" * 70)
    print()
    print("Update your configs/site.yaml with:")
    print()
    print("detector:")
    print("  onnx_path: models/yolo11n.onnx")
    print("  engine_path: null")
    print("  conf_threshold: 0.5")
    print("  iou_threshold: 0.5")
    print("  classes:")
    print("    person: 0  # COCO class 0 = person")
    print("    product: [39, 40, 41, 42, 43, 44, 45, 46]  # bottle, cup, fork, knife, spoon, bowl, wine glass, banana")
    print()
    print("=" * 70)
    print()
    print("YOLO11 COCO Classes (for reference):")
    print("  0: person")
    print("  39: bottle")
    print("  40: wine glass")
    print("  41: cup")
    print("  42: fork")
    print("  43: knife")
    print("  44: spoon")
    print("  45: bowl")
    print("  46: banana")
    print("  47: apple")
    print("  ...and more (80 total COCO classes)")
    print()
    print("=" * 70)
    print("Next Steps:")
    print("=" * 70)
    print("1. Update configs/site.yaml (see above)")
    print("2. Download OSNet model for person ReID:")
    print("     python scripts/setup_osnet.py")
    print("3. Start the backend:")
    print("     python -m uvicorn services.api.main:app --host 0.0.0.0 --port 8000")
    print("4. Open http://localhost:3000/cameras to see live detection")
    print("=" * 70)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())

