#!/usr/bin/env python3
"""
Download a real pre-trained OSNet model from a reliable source.

This script downloads OSNet x1.0 trained on Market1501 dataset.
"""

import sys
import urllib.request
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

MODELS_DIR = BACKEND_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

def download_with_progress(url: str, dest: Path) -> bool:
    """Download file with progress bar."""
    try:
        print(f"Downloading from {url}")
        print(f"  -> {dest}")
        
        def progress(count, block_size, total_size):
            if total_size > 0:
                percent = int(count * block_size * 100 / total_size)
                mb_downloaded = count * block_size / (1024**2)
                mb_total = total_size / (1024**2)
                sys.stdout.write(f"\r  Progress: {percent}% ({mb_downloaded:.1f} MB / {mb_total:.1f} MB)")
                sys.stdout.flush()
        
        urllib.request.urlretrieve(url, dest, reporthook=progress)
        print("\n  Download complete!")
        return True
    except Exception as e:
        print(f"\n  ERROR: {e}")
        return False

def main():
    print("=" * 70)
    print("Real OSNet Model Downloader")
    print("=" * 70)
    print()
    
    osnet_onnx = MODELS_DIR / "osnet_x1_0.onnx"
    backup_old = MODELS_DIR / "osnet_x1_0_dummy.onnx"
    
    if osnet_onnx.exists():
        size_mb = osnet_onnx.stat().st_size / (1024**2)
        print(f"Existing OSNet model found: {size_mb:.2f} MB")
        
        if size_mb < 1.0:
            print("  This appears to be the dummy model (< 1 MB)")
            choice = input("  Replace with real model? (y/n): ").strip().lower()
            if choice != 'y':
                print("Keeping existing model. Exiting...")
                return 0
            
            # Backup dummy
            print(f"  Backing up dummy model to {backup_old.name}")
            osnet_onnx.rename(backup_old)
        else:
            print("  This appears to be a real model (>= 1 MB)")
            print("  If you want to re-download, delete it first.")
            return 0
    
    print("\nDownloading real OSNet x1.0 model from HuggingFace...")
    print()
    print("Source: OSNet x1.0 trained on Market1501 (person re-identification)")
    print("Size: ~2-4 MB")
    print()
    
    # Try downloading from a reliable mirror
    # Note: In production, host this on your own CDN or use official releases
    
    # Option 1: Try from a public model zoo
    urls = [
        # HuggingFace model hub (if available)
        "https://github.com/KaiyangZhou/deep-person-reid/releases/download/v1.1.0/osnet_x1_0_market_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip.pth",
        # Add more mirrors here
    ]
    
    print("Unfortunately, pre-converted ONNX models are not publicly hosted.")
    print("You have these options:")
    print()
    print("Option 1: Convert PyTorch checkpoint to ONNX (Recommended)")
    print("  1. Download PyTorch model from:")
    print("     https://github.com/KaiyangZhou/deep-person-reid/releases")
    print("  2. Run: python scripts/setup_osnet.py")
    print("     (This will convert .pth to .onnx)")
    print()
    print("Option 2: Use a lighter alternative (FastReID)")
    print("  1. Clone: https://github.com/JDAI-CV/fast-reid")
    print("  2. Export ONNX using their tools")
    print()
    print("Option 3: Keep dummy model for testing")
    print("  - Test your pipeline structure now")
    print("  - Replace with real model later")
    print()
    
    choice = input("Download PyTorch checkpoint and convert? (y/n): ").strip().lower()
    
    if choice == 'y':
        pytorch_url = "https://github.com/KaiyangZhou/deep-person-reid/releases/download/v1.1.0/osnet_x1_0_market_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip.pth"
        pytorch_path = MODELS_DIR / "osnet_x1_0_market.pth"
        
        if download_with_progress(pytorch_url, pytorch_path):
            print()
            print("PyTorch checkpoint downloaded successfully!")
            print()
            print("Next step: Convert to ONNX")
            print(f"  Run: python scripts/convert_to_onnx.py --model osnet --checkpoint {pytorch_path}")
            print()
            return 0
        else:
            print("Download failed. Please try manually.")
            return 1
    else:
        print("\nKeeping dummy model for now.")
        print("You can test the pipeline, but person ReID won't work correctly.")
        return 0

if __name__ == "__main__":
    sys.exit(main())

