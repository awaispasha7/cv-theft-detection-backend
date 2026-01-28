from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.types import Track


def draw_tracks_bgr(img_bgr: np.ndarray, tracks: Iterable[Track], label_map: dict[int, str] | None = None) -> np.ndarray:
    """
    Draw track boxes + labels on a BGR uint8 image.
    Uses Pillow (works well on Windows even when OpenCV is missing).
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr

    rgb = img_bgr[:, :, ::-1]
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    label_map = label_map or {}

    for t in tracks:
        x1, y1, x2, y2 = float(t.bbox.x1), float(t.bbox.y1), float(t.bbox.x2), float(t.bbox.y2)
        cls = label_map.get(int(t.class_id)) or ("person" if (t.class_id == 0) else f"cls_{t.class_id}")
        gid = t.global_person_id if t.global_person_id else str(t.track_id)
        label = f"{cls} #{gid} {t.score:.2f}"

        # Color: person=green, others=orange
        color = (0, 255, 0) if t.class_id == 0 else (255, 165, 0)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        # Label background (using textbbox for Pillow 10+)
        pad = 2
        if font:
            try:
                bbox = draw.textbbox((0, 0), label, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            except Exception:
                tw, th = len(label) * 6, 12
        else:
            tw, th = len(label) * 6, 12
        tx1, ty1 = x1, max(0, y1 - th - 2 * pad)
        draw.rectangle([tx1, ty1, tx1 + tw + 2 * pad, ty1 + th + 2 * pad], fill=(0, 0, 0))
        draw.text((tx1 + pad, ty1 + pad), label, fill=color, font=font)

    out_rgb = np.asarray(im)
    return out_rgb[:, :, ::-1].copy()


