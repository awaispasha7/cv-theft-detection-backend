#!/usr/bin/env python3
"""
Download and convert a real OSNet model for person re-identification.

This replaces the dummy model with a production-ready trained model.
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
    print("OSNet Real Model Setup")
    print("=" * 70)
    print()
    
    osnet_pytorch = MODELS_DIR / "osnet_x1_0_market.pth"
    osnet_onnx = MODELS_DIR / "osnet_x1_0.onnx"
    osnet_backup = MODELS_DIR / "osnet_x1_0_dummy.onnx"
    
    # Backup dummy model if it exists
    if osnet_onnx.exists():
        size_mb = osnet_onnx.stat().st_size / (1024**2)
        if size_mb < 1.0:
            print(f"Found dummy model ({size_mb:.2f} MB)")
            print(f"  Backing up to {osnet_backup.name}")
            osnet_onnx.rename(osnet_backup)
        else:
            print(f"Found existing OSNet model ({size_mb:.1f} MB)")
            choice = input("  Replace with fresh download? (y/n): ").strip().lower()
            if choice != 'y':
                return 0
    
    print("\nStep 1: Download OSNet PyTorch checkpoint")
    print("  Source: torchreid (Market1501 trained)")
    print()
    
    # Download PyTorch model
    pytorch_url = "https://github.com/KaiyangZhou/deep-person-reid/releases/download/v1.1.0/osnet_x1_0_market_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip.pth"
    
    if not osnet_pytorch.exists():
        if not download_with_progress(pytorch_url, osnet_pytorch):
            print("\nFailed to download PyTorch checkpoint.")
            print("You can manually download from:")
            print(f"  {pytorch_url}")
            print(f"  Save to: {osnet_pytorch}")
            return 1
    else:
        print(f"PyTorch checkpoint already exists at {osnet_pytorch}")
    
    print("\nStep 2: Convert PyTorch to ONNX")
    print()
    
    try:
        import torch
        import onnx
        
        print("Loading PyTorch model...")
        
        # Create OSNet model architecture
        try:
            from torchreid.models import build_model
            
            model = build_model(
                name='osnet_x1_0',
                num_classes=751,  # Market1501 num classes
                loss='softmax',
                pretrained=False
            )
        except ImportError:
            print("ERROR: torchreid not installed")
            print("\nInstall with: pip install torchreid")
            print("Or: pip install git+https://github.com/KaiyangZhou/deep-person-reid.git")
            return 1
        
        # Load weights
        print("Loading checkpoint weights...")
        checkpoint = torch.load(str(osnet_pytorch), map_location='cpu')
        
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.eval()
        
        # Export to ONNX
        print("Exporting to ONNX (this may take a minute)...")
        dummy_input = torch.randn(1, 3, 256, 128)  # OSNet input size: H=256, W=128
        
        torch.onnx.export(
            model,
            dummy_input,
            str(osnet_onnx),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=['images'],
            output_names=['features'],
            dynamic_axes={
                'images': {0: 'batch_size'},
                'features': {0: 'batch_size'}
            }
        )
        
        # Verify ONNX model
        print("Verifying ONNX model...")
        onnx_model = onnx.load(str(osnet_onnx))
        onnx.checker.check_model(onnx_model)
        
        print(f"\nSUCCESS: OSNet model saved to {osnet_onnx}")
        print(f"  File size: {osnet_onnx.stat().st_size / (1024**2):.1f} MB")
        print()
        print("Update configs/site.yaml:")
        print("  reid:")
        print("    onnx_path: models/osnet_x1_0.onnx")
        print("    input_size: [256, 128]  # height, width")
        print()
        print("This model is trained on Market1501 and will provide real person ReID!")
        
        return 0
        
    except Exception as e:
        print(f"ERROR: Failed to convert model: {e}")
        print("\nMake sure you have:")
        print("  pip install torch onnx torchreid")
        return 1

if __name__ == "__main__":
    sys.exit(main())

