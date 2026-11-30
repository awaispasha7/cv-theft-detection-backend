#!/usr/bin/env python3
"""Download RTMPose-s (body7, 17 COCO keypoints, 256x192, Apache-2.0) ONNX -> models/rtmpose_s_256x192.onnx."""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
       "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip")
OUT = BACKEND_DIR / "models" / "rtmpose_s_256x192.onnx"


def main() -> int:
    if not OUT.exists():
        OUT.parent.mkdir(exist_ok=True)
        for attempt in range(5):  # the host resets connections now and then
            try:
                data = urllib.request.urlopen(URL, timeout=60).read()
                break
            except OSError as e:
                print(f"download failed ({e}), retry {attempt + 1}/5")
        else:
            return 1
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            OUT.write_bytes(z.read(next(n for n in z.namelist() if n.endswith("end2end.onnx"))))
    from core.vision.ort import create_session

    s = create_session(str(OUT))
    for kind, items in (("input", s.get_inputs()), ("output", s.get_outputs())):
        for i in items:
            print(f"{kind}: {i.name} {i.shape}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
