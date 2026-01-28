#!/usr/bin/env python3
"""
Convert PyTorch models to ONNX format for inference.

This script helps convert:
1. RT-DETR models from PyTorch to ONNX
2. OSNet/FastReID models from PyTorch to ONNX

Usage:
    python scripts/convert_to_onnx.py --model rtdetr --checkpoint path/to/checkpoint.pth
    python scripts/convert_to_onnx.py --model osnet --checkpoint path/to/checkpoint.pth
"""

import argparse
import sys
from pathlib import Path

# Add backend to path
BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

MODELS_DIR = BACKEND_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

def convert_rtdetr(checkpoint_path: Path, output_path: Path) -> None:
    """Convert RT-DETR model to ONNX."""
    try:
        import torch
        import onnx
        from rtdetr_pytorch import RTDETR
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("\nInstall required packages:")
        print("  pip install torch onnx rtdetr-pytorch")
        sys.exit(1)
    
    print(f"Loading RT-DETR checkpoint from {checkpoint_path}")
    
    # Load model
    model = RTDETR(checkpoint_path)
    model.eval()
    
    # Dummy input (1, 3, 640, 640)
    dummy_input = torch.randn(1, 3, 640, 640)
    
    print(f"Exporting to ONNX: {output_path}")
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=16,
        do_constant_folding=True,
        input_names=['images'],
        output_names=['labels', 'boxes', 'scores'],
        dynamic_axes={
            'images': {0: 'batch_size'},
            'labels': {0: 'batch_size'},
            'boxes': {0: 'batch_size'},
            'scores': {0: 'batch_size'}
        }
    )
    
    # Verify ONNX model
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    
    print(f"✓ RT-DETR ONNX model saved to {output_path}")
    print(f"  File size: {output_path.stat().st_size / (1024**2):.1f} MB")

def convert_osnet(checkpoint_path: Path, output_path: Path) -> None:
    """Convert OSNet model to ONNX."""
    try:
        import torch
        import onnx
        from torchreid.models import build_model
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("\nInstall required packages:")
        print("  pip install torch onnx torchreid")
        sys.exit(1)
    
    print(f"Loading OSNet checkpoint from {checkpoint_path}")
    
    # Build model
    model = build_model(
        name='osnet_x1_0',
        num_classes=1000,  # Will be ignored for feature extraction
        loss='softmax',
        pretrained=False
    )
    
    # Load weights
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
    model.eval()
    
    # Dummy input (1, 3, 256, 128) - OSNet standard input size
    dummy_input = torch.randn(1, 3, 256, 128)
    
    print(f"Exporting to ONNX: {output_path}")
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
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
    
    # Verify ONNX model
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    
    print(f"✓ OSNet ONNX model saved to {output_path}")
    print(f"  File size: {output_path.stat().st_size / (1024**2):.1f} MB")

def main():
    parser = argparse.ArgumentParser(description="Convert PyTorch models to ONNX")
    parser.add_argument(
        "--model",
        choices=["rtdetr", "osnet"],
        required=True,
        help="Model type to convert"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to PyTorch checkpoint"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output ONNX path (default: models/<model_name>.onnx)"
    )
    
    args = parser.parse_args()
    
    if not args.checkpoint.exists():
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
    
    # Determine output path
    if args.output is None:
        output_name = f"{args.model}.onnx"
        args.output = MODELS_DIR / output_name
    
    print("=" * 70)
    print("PyTorch → ONNX Converter")
    print("=" * 70)
    print(f"Model type: {args.model}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Output:     {args.output}")
    print()
    
    if args.model == "rtdetr":
        convert_rtdetr(args.checkpoint, args.output)
    elif args.model == "osnet":
        convert_osnet(args.checkpoint, args.output)
    
    print()
    print("✓ Conversion complete!")
    print()
    print("Next steps:")
    print(f"  1. Update configs/site.yaml:")
    print(f"       detector:")
    print(f"         onnx_path: {args.output}")
    print("  2. Test the model with your cameras")

if __name__ == "__main__":
    main()

