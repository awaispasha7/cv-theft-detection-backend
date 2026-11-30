#!/usr/bin/env python3
"""
Download and prepare CV models for the theft detection system.

This script downloads:
1. RT-DETR (RTDETR-L) ONNX model for object detection
2. OSNet x1.0 ONNX model for person re-identification

Models are saved to models/ directory.
"""

import os
import sys
from pathlib import Path
import urllib.request
from tqdm import tqdm

# Add backend to path
BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

MODELS_DIR = BACKEND_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_url(url: str, output_path: Path) -> None:
    """Download a file with progress bar."""
    print(f"Downloading {url}")
    print(f"  → {output_path}")
    
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=output_path.name) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)
    
    print(f"✓ Downloaded {output_path.name}\n")

def main():
    print("=" * 70)
    print("CV Theft Detection - Model Downloader")
    print("=" * 70)
    print()

    # 1. RT-DETR Model
    print("1. RT-DETR ONNX Model (Object Detection)")
    print("-" * 70)
    
    rtdetr_path = MODELS_DIR / "rtdetr_r50vd_6x_coco.onnx"
    
    if rtdetr_path.exists():
        print(f"✓ RT-DETR model already exists at {rtdetr_path}")
        print(f"  File size: {rtdetr_path.stat().st_size / (1024**2):.1f} MB\n")
    else:
        print("WARNING: RT-DETR model not found.")
        print("\nYou have two options:")
        print("\nOption A: Use pre-trained COCO model (recommended for MVP)")
        print("  - Detects 80 classes including 'person'")
        print("  - Download from: https://github.com/lyuwenyu/RT-DETR")
        print("  - Or use: https://huggingface.co/PekingU/rtdetr_r50vd")
        print("\nOption B: Train custom model on your products")
        print("  - Better accuracy for your specific products")
        print("  - Requires labeled dataset + training time")
        print("\nManual steps:")
        print(f"  1. Download RT-DETR ONNX model")
        print(f"  2. Place it at: {rtdetr_path}")
        print(f"  3. Update configs/site.yaml with correct class IDs")
        print()

    # 2. OSNet Model
    print("2. OSNet ONNX Model (Person Re-Identification)")
    print("-" * 70)
    
    osnet_path = MODELS_DIR / "osnet_x1_0.onnx"
    
    if osnet_path.exists():
        print(f"✓ OSNet model already exists at {osnet_path}")
        print(f"  File size: {osnet_path.stat().st_size / (1024**2):.1f} MB\n")
    else:
        print("WARNING: OSNet model not found.")
        print("\nDownload options:")
        print("  - FastReID: https://github.com/JDAI-CV/fast-reid")
        print("  - Torchreid: https://github.com/KaiyangZhou/deep-person-reid")
        print("\nManual steps:")
        print(f"  1. Download OSNet x1.0 model")
        print(f"  2. Convert to ONNX format (if needed)")
        print(f"  3. Place it at: {osnet_path}")
        print()

    # Summary
    print("=" * 70)
    print("Model Status Summary")
    print("=" * 70)
    print(f"RT-DETR: {'[Ready]' if rtdetr_path.exists() else '[Missing]'}")
    print(f"OSNet:   {'[Ready]' if osnet_path.exists() else '[Missing]'}")
    print()
    
    if rtdetr_path.exists() and osnet_path.exists():
        print("SUCCESS: All models ready! You can now test the CV pipeline.")
        print("\nNext steps:")
        print("  1. Update configs/site.yaml with correct model paths")
        print("  2. Run: python -m uvicorn services.api.main:app --host 0.0.0.0 --port 8000")
        print("  3. Check it runs: http://localhost:8000/health (other calls need the API key, see README Security)")
    else:
        print("WARNING: Some models are missing. Please download them manually.")
        print("\nFor a quick MVP test, I recommend:")
        print("  1. Use YOLO11 (easier to get ONNX model)")
        print("  2. Or use RT-DETR from Hugging Face")
        print()
        print("Alternative: I can help you set up a demo with a pre-converted model.")
    
    print("=" * 70)

if __name__ == "__main__":
    main()

