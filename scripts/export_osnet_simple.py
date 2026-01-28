#!/usr/bin/env python3
"""
Simple OSNet export using cached weights (already downloaded).
"""

import sys
import torch
import onnx
from pathlib import Path
import tempfile
import shutil

BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

MODELS_DIR = BACKEND_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

def main():
    print("=" * 70)
    print("OSNet ONNX Export (Using Cached Weights)")
    print("=" * 70)
    print()
    
    # Weights should already be cached from previous attempt
    cache_path = Path.home() / ".cache" / "torch" / "checkpoints" / "osnet_x1_0_imagenet.pth"
    
    if not cache_path.exists():
        print(f"ERROR: Cached weights not found at {cache_path}")
        print("Run download_osnet_zoo.py first to download weights.")
        return 1
    
    print(f"Using cached weights: {cache_path}")
    print(f"  Size: {cache_path.stat().st_size / (1024**2):.1f} MB")
    print()
    
    try:
        import torchreid
        
        # Build model
        print("Building OSNet model...")
        model = torchreid.models.build_model(
            name='osnet_x1_0',
            num_classes=1000,
            loss='softmax',
            pretrained=False  # Don't download again
        )
        
        # Load cached weights manually
        print("Loading cached weights...")
        state_dict = torch.load(cache_path, map_location='cpu')
        model.load_state_dict(state_dict)
        model.eval()
        
        print("Model loaded successfully!")
        print()
        
        # Export to temp dir first (avoids Windows path issues)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "osnet_temp.onnx"
            
            print(f"Exporting to temporary location...")
            dummy_input = torch.randn(1, 3, 256, 128)
            
            # Use simpler export (no external data)
            torch.onnx.export(
                model,
                dummy_input,
                str(tmp_path),
                export_params=True,
                opset_version=14,  # Use older stable opset
                do_constant_folding=True,
                input_names=['images'],
                output_names=['features']
            )
            
            # Move to final location (both .onnx and .data files if they exist)
            final_path = MODELS_DIR / "osnet_x1_0.onnx"
            print(f"Moving to {final_path}...")
            shutil.copy(str(tmp_path), str(final_path))
            
            # Also copy external data file if it exists
            tmp_data = Path(str(tmp_path) + ".data")
            if tmp_data.exists():
                final_data = Path(str(final_path) + ".data")
                print(f"Copying external data to {final_data}...")
                shutil.copy(str(tmp_data), str(final_data))
        
        # Verify
        print("Verifying ONNX model...")
        onnx_model = onnx.load(str(final_path))
        onnx.checker.check_model(onnx_model)
        
        print(f"\nSUCCESS: OSNet model saved to {final_path}")
        print(f"  File size: {final_path.stat().st_size / (1024**2):.1f} MB")
        print()
        print("This is a REAL trained OSNet model!")
        print("Configuration already set in configs/site.yaml")
        
        return 0
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())

