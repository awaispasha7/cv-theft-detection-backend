from __future__ import annotations

import numpy as np


def resize_bgr(img_bgr: np.ndarray, size_wh: tuple[int, int]) -> np.ndarray:
    """
    Resize BGR uint8 image to (w,h).
    Prefers Pillow for Windows robustness; falls back to OpenCV if available.
    """
    w, h = int(size_wh[0]), int(size_wh[1])
    try:
        from PIL import Image

        rgb = img_bgr[:, :, ::-1]
        pil = Image.fromarray(rgb)
        pil = pil.resize((w, h), resample=Image.BILINEAR)
        rgb2 = np.asarray(pil)
        return rgb2[:, :, ::-1]
    except Exception:
        try:
            import cv2

            return cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        except Exception as e:
            raise RuntimeError("No image resize backend available (install Pillow or fix OpenCV).") from e


