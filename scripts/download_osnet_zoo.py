#!/usr/bin/env python3
"""
Download OSNet using torchreid's model zoo (built-in download).
"""

import sys
import torch
import onnx
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

MODELS_DIR = BACKEND_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

def main():
    print("=" * 70)
    print("OSNet Model Zoo Download")
    print("=" * 70)
    print()
    
    osnet_onnx = MODELS_DIR / "osnet_x1_0.onnx"
    osnet_backup = MODELS_DIR / "osnet_x1_0_dummy.onnx"
    
    # Backup dummy if exists
    if osnet_onnx.exists():
        size_mb = osnet_onnx.stat().st_size / (1024**2)
        if size_mb < 1.0:
            print(f"Backing up dummy model to {osnet_backup.name}")
            osnet_onnx.rename(osnet_backup)
    
    print("Downloading OSNet from torchreid model zoo...")
    print("  This will download pretrained weights automatically")
    print()
    
    try:
        import torchreid
        
        # Build model with pretrained weights (will auto-download)
        print("Loading OSNet x1.0 with pretrained weights...")
        model = torchreid.models.build_model(
            name='osnet_x1_0',
            num_classes=1000,  # Will be ignored for feature extraction
            loss='softmax',
            pretrained=True  # Auto-download pretrained weights
        )
        model.eval()
        
        print("Model loaded successfully!")
        print("Exporting to ONNX...")
        
        # Dummy input (H=256, W=128 for OSNet)
        dummy_input = torch.randn(1, 3, 256, 128)
        
        # Export to ONNX (use opset 18 as torch recommends, avoid external data)
        torch.onnx.export(
            model,
            dummy_input,
            str(osnet_onnx),
            export_params=True,
            opset_version=18,
            do_constant_folding=True,
            input_names=['images'],
            output_names=['features'],
            verbose=False
        )
        
        # Verify
        print("Verifying ONNX model...")
        onnx_model = onnx.load(str(osnet_onnx))
        onnx.checker.check_model(onnx_model)
        
        print(f"\nSUCCESS: OSNet model saved to {osnet_onnx}")
        print(f"  File size: {osnet_onnx.stat().st_size / (1024**2):.1f} MB")
        print()
        print("This is a REAL trained OSNet model for person re-identification!")
        print()
        print("Config is already updated in configs/site.yaml")
        print("  reid:")
        print("    onnx_path: models/osnet_x1_0.onnx")
        print("    input_size: [256, 128]")
        
        return 0
        
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())

