#!/usr/bin/env python3
"""
Setup script for OSNet person re-identification model.

This script helps download and prepare OSNet for cross-camera person tracking.
"""

import sys
import urllib.request
from pathlib import Path

# Add backend to path
BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

MODELS_DIR = BACKEND_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

def download_file(url: str, dest: Path) -> bool:
    """Download a file with progress."""
    try:
        print(f"Downloading from {url}")
        print(f"  -> {dest}")
        
        def progress(count, block_size, total_size):
            percent = int(count * block_size * 100 / total_size)
            sys.stdout.write(f"\r  Progress: {percent}% ({count * block_size / (1024**2):.1f} MB)")
            sys.stdout.flush()
        
        urllib.request.urlretrieve(url, dest, reporthook=progress)
        print("\n  Download complete!")
        return True
    except Exception as e:
        print(f"\n  ERROR: {e}")
        return False

def convert_pytorch_to_onnx(checkpoint_path: Path, output_path: Path) -> bool:
    """Convert PyTorch OSNet model to ONNX."""
    try:
        import torch
        import onnx
        print("\nAttempting automatic conversion to ONNX...")
        
        # Try to load with torchreid
        try:
            from torchreid.models import build_model
            
            print("  Building OSNet model...")
            model = build_model(
                name='osnet_x1_0',
                num_classes=1000,
                loss='softmax',
                pretrained=False
            )
            
            # Load checkpoint
            print(f"  Loading weights from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            
            if 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            model.eval()
            
            # Export to ONNX
            print(f"  Exporting to ONNX: {output_path}")
            dummy_input = torch.randn(1, 3, 256, 128)  # OSNet input size
            
            torch.onnx.export(
                model,
                dummy_input,
                str(output_path),
                export_params=True,
                opset_version=16,
                do_constant_folding=True,
                input_names=['images'],
                output_names=['features'],
                dynamic_axes={
                    'images': {0: 'batch_size'},
                    'features': {0: 'batch_size'}
                }
            )
            
            # Verify ONNX
            onnx_model = onnx.load(str(output_path))
            onnx.checker.check_model(onnx_model)
            
            print(f"  SUCCESS: ONNX model saved to {output_path}")
            print(f"  File size: {output_path.stat().st_size / (1024**2):.1f} MB")
            return True
            
        except ImportError:
            print("  ERROR: torchreid not installed")
            print("  Install with: pip install torchreid")
            return False
            
    except Exception as e:
        print(f"  ERROR during conversion: {e}")
        return False

def main():
    print("=" * 70)
    print("OSNet Model Setup (Person Re-Identification)")
    print("=" * 70)
    print()
    
    osnet_onnx = MODELS_DIR / "osnet_x1_0.onnx"
    
    if osnet_onnx.exists():
        print(f"OSNet ONNX model already exists at {osnet_onnx}")
        print(f"  File size: {osnet_onnx.stat().st_size / (1024**2):.1f} MB")
        print("\nIf you want to re-download, delete this file first.")
        return 0
    
    print("OSNet is used for person re-identification across cameras.")
    print("This allows the system to track the same person even when they")
    print("move between camera views.")
    print()
    print("=" * 70)
    print("Download Options")
    print("=" * 70)
    print()
    print("Option 1: Pre-converted ONNX (Easiest)")
    print("  - Ready to use, no conversion needed")
    print("  - Download from: https://github.com/JDAI-CV/fast-reid/releases")
    print()
    print("Option 2: PyTorch checkpoint (Requires conversion)")
    print("  - Need to convert to ONNX format")
    print("  - Requires: torch, onnx, torchreid")
    print()
    
    choice = input("Which option? (1 for ONNX, 2 for PyTorch, q to quit): ").strip().lower()
    
    if choice == 'q':
        print("Exiting...")
        return 0
    
    elif choice == '1':
        print("\nManual download required:")
        print("  1. Visit: https://github.com/JDAI-CV/fast-reid/releases")
        print("  2. Download OSNet x1.0 ONNX model")
        print(f"  3. Place it at: {osnet_onnx}")
        print()
        print("Alternative sources:")
        print("  - https://huggingface.co/models?search=osnet")
        print("  - https://github.com/KaiyangZhou/deep-person-reid")
        return 0
    
    elif choice == '2':
        print("\nPyTorch to ONNX conversion:")
        print()
        
        # Try to download a pretrained model
        osnet_pytorch = MODELS_DIR / "osnet_x1_0.pth"
        
        if not osnet_pytorch.exists():
            print("Attempting to download OSNet PyTorch checkpoint...")
            url = "https://github.com/KaiyangZhou/deep-person-reid/releases/download/v1.1.0/osnet_x1_0_market_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip.pth"
            
            if download_file(url, osnet_pytorch):
                print()
            else:
                print("\nDownload failed. Please manually download OSNet checkpoint.")
                print("Place it at:", osnet_pytorch)
                return 1
        
        # Convert to ONNX
        if convert_pytorch_to_onnx(osnet_pytorch, osnet_onnx):
            print("\nSUCCESS: OSNet model ready!")
        else:
            print("\nConversion failed. See error messages above.")
            print("You may need to install additional dependencies:")
            print("  pip install torch onnx torchreid")
            return 1
    
    else:
        print("Invalid choice. Exiting...")
        return 1
    
    print()
    print("=" * 70)
    print("Configuration Update Required")
    print("=" * 70)
    print()
    print("Update your configs/site.yaml with:")
    print()
    print("reid:")
    print("  onnx_path: models/osnet_x1_0.onnx")
    print("  engine_path: null")
    print("  input_size: [256, 128]  # height, width")
    print("  similarity_threshold: 0.7")
    print()
    print("=" * 70)
    print("Next Steps:")
    print("=" * 70)
    print("1. Update configs/site.yaml (see above)")
    print("2. Start the backend:")
    print("     python -m uvicorn services.api.main:app --host 0.0.0.0 --port 8000")
    print("3. Open http://localhost:3000/cameras to see live tracking")
    print("=" * 70)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())

