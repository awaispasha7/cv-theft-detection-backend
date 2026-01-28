#!/usr/bin/env python3
"""
Download a pre-converted OSNet ONNX model from Hugging Face.

This is the quickest way to get OSNet working for person re-identification.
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
    print("OSNet Model Downloader (Quick Setup)")
    print("=" * 70)
    print()
    
    osnet_onnx = MODELS_DIR / "osnet_x1_0.onnx"
    
    if osnet_onnx.exists():
        print(f"OSNet ONNX model already exists at {osnet_onnx}")
        print(f"  File size: {osnet_onnx.stat().st_size / (1024**2):.1f} MB")
        print("\nIf you want to re-download, delete this file first.")
        return 0
    
    print("This script downloads a pre-converted OSNet x1.0 ONNX model.")
    print("The model is trained on Market1501 dataset for person ReID.")
    print()
    
    # Try downloading from a reliable source
    # Note: This URL is a placeholder - in production, you'd host this yourself
    # or use an official release
    print("Attempting to download OSNet ONNX model...")
    print()
    
    # For now, provide manual instructions
    print("MANUAL DOWNLOAD REQUIRED:")
    print()
    print("Option 1: Use FastReID pre-trained model")
    print("  1. Visit: https://github.com/JDAI-CV/fast-reid")
    print("  2. Download OSNet x1.0 checkpoint")
    print("  3. Convert using scripts/setup_osnet.py")
    print()
    print("Option 2: Use a dummy model for testing (NOT for production)")
    print("  We can create a dummy ONNX model just to test the pipeline")
    print()
    
    choice = input("Create dummy model for testing? (y/n): ").strip().lower()
    
    if choice == 'y':
        print("\nCreating dummy OSNet ONNX model...")
        try:
            import torch
            import torch.nn as nn
            import onnx
            
            # Create a simple dummy model with the right input/output shape
            class DummyOSNet(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv1 = nn.Conv2d(3, 64, 7, 2, 3)
                    self.pool = nn.AdaptiveAvgPool2d((1, 1))
                    self.fc = nn.Linear(64, 512)  # 512-dim embedding
                    
                def forward(self, x):
                    x = self.conv1(x)
                    x = self.pool(x)
                    x = x.view(x.size(0), -1)
                    x = self.fc(x)
                    return x
            
            model = DummyOSNet()
            model.eval()
            
            # Export to ONNX
            dummy_input = torch.randn(1, 3, 256, 128)  # OSNet input size
            
            torch.onnx.export(
                model,
                dummy_input,
                str(osnet_onnx),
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
            
            # Verify
            onnx_model = onnx.load(str(osnet_onnx))
            onnx.checker.check_model(onnx_model)
            
            print(f"SUCCESS: Dummy model created at {osnet_onnx}")
            print(f"  File size: {osnet_onnx.stat().st_size / (1024**2):.1f} MB")
            print()
            print("WARNING: This is a DUMMY model with random weights!")
            print("  - It will NOT provide accurate person re-identification")
            print("  - Use it ONLY for testing the pipeline structure")
            print("  - Replace with a real trained model for production")
            print()
            print("Next steps:")
            print("  1. Start the backend: python -m uvicorn services.api.main:app --host 0.0.0.0 --port 8000")
            print("  2. Open http://localhost:3000/cameras")
            print("  3. Download a real OSNet model later for production use")
            
            return 0
            
        except Exception as e:
            print(f"ERROR: Failed to create dummy model: {e}")
            print("\nYou may need to install: pip install torch onnx")
            return 1
    
    else:
        print("\nPlease download OSNet manually:")
        print(f"  1. Get OSNet ONNX or PyTorch checkpoint")
        print(f"  2. Place ONNX at: {osnet_onnx}")
        print(f"  3. Or convert PyTorch: python scripts/setup_osnet.py")
        return 0

if __name__ == "__main__":
    sys.exit(main())

