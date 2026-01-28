from __future__ import annotations

import asyncio
import time
from io import BytesIO

import numpy as np
from fastapi import Request
from fastapi.responses import StreamingResponse
from PIL import Image

from core.runtime.framehub import FrameHub


def _encode_jpeg_bgr(img_bgr: np.ndarray, quality: int = 80) -> bytes:
    rgb = img_bgr[:, :, ::-1]
    im = Image.fromarray(rgb)
    buf = BytesIO()
    im.save(buf, format="JPEG", quality=int(quality), optimize=True)
    return buf.getvalue()


def mjpeg_stream(
    request: Request,
    framehub: FrameHub,
    camera_id: str,
    fallback_framehub: FrameHub | None = None,
    fps: int = 10,
    quality: int = 80,
) -> StreamingResponse:
    boundary = "frame"
    interval = 1.0 / float(max(1, int(fps)))

    async def gen():
        # Emit frames until the client disconnects.
        while True:
            if await request.is_disconnected():
                return

            lf = framehub.get(camera_id)
            if lf is None and fallback_framehub is not None:
                lf = fallback_framehub.get(camera_id)

            if lf is None:
                img = np.zeros((360, 640, 3), dtype=np.uint8)
            else:
                img = lf.image

            try:
                jpg = _encode_jpeg_bgr(img, quality=quality)
            except Exception:
                # If encoding fails for any reason, keep stream alive.
                await asyncio.sleep(0.1)
                continue

            yield (
                f"--{boundary}\r\n"
                "Content-Type: image/jpeg\r\n"
                f"Content-Length: {len(jpg)}\r\n\r\n"
            ).encode("utf-8") + jpg + b"\r\n"

            await asyncio.sleep(interval)

    return StreamingResponse(gen(), media_type=f"multipart/x-mixed-replace; boundary={boundary}")


