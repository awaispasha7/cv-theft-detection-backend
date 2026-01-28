from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from typing import Any

from fastapi.responses import HTMLResponse

from core.runtime.framehub import FrameHub


class WebRtcServer:
    """
    Minimal LAN-first WebRTC publisher:
    - Browser creates an offer and POSTs to /webrtc/offer
    - Server responds with an answer and pushes video from the latest decoded frames
    """

    def __init__(self, framehub: FrameHub):
        self._framehub = framehub
        self._pcs: set[Any] = set()

    def close_all(self) -> None:
        # best-effort close on shutdown
        for pc in list(self._pcs):
            try:
                coro = pc.close()
                if asyncio.iscoroutine(coro):
                    # can't await here safely; schedule
                    asyncio.create_task(coro)
            except Exception:
                pass
        self._pcs.clear()

    def viewer_page(self, camera_id: str) -> HTMLResponse:
        # Simple viewer for LAN usage.
        html = f"""<!doctype html>
<html>
  <head>
    <meta charset="utf-8"/>
    <title>View {camera_id}</title>
    <style>
      body {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial; margin: 16px; }}
      #status {{ margin-bottom: 12px; }}
      video {{ width: 100%; max-width: 1100px; background: #111; border-radius: 10px; }}
      .ok {{ color: #0a0; }}
      .bad {{ color: #a00; }}
      code {{ background: #eee; padding: 2px 6px; border-radius: 6px; }}
    </style>
  </head>
  <body>
    <h3>Camera: <code>{camera_id}</code></h3>
    <div id="status">Connecting…</div>
    <video id="v" autoplay playsinline muted></video>
    <script>
      const statusEl = document.getElementById('status');
      const videoEl = document.getElementById('v');

      async function start() {{
        try {{
          const pc = new RTCPeerConnection({{
            iceServers: [],  // LAN-first; add STUN/TURN later if needed
          }});

          pc.oniceconnectionstatechange = () => {{
            const s = pc.iceConnectionState;
            statusEl.textContent = 'ICE: ' + s;
            statusEl.className = (s === 'connected' || s === 'completed') ? 'ok' : (s === 'failed' ? 'bad' : '');
          }};

          pc.ontrack = (evt) => {{
            videoEl.srcObject = evt.streams[0];
          }};

          // Receive-only.
          pc.addTransceiver('video', {{ direction: 'recvonly' }});

          const offer = await pc.createOffer();
          await pc.setLocalDescription(offer);

          // Wait briefly for ICE candidates (non-trickle).
          await new Promise((resolve) => {{
            if (pc.iceGatheringState === 'complete') return resolve();
            const to = setTimeout(resolve, 1000);
            pc.onicegatheringstatechange = () => {{
              if (pc.iceGatheringState === 'complete') {{
                clearTimeout(to);
                resolve();
              }}
            }};
          }});

          const res = await fetch('/webrtc/offer', {{
            method: 'POST',
            headers: {{ 'Content-Type': 'application/json' }},
            body: JSON.stringify({{
              camera_id: '{camera_id}',
              sdp: pc.localDescription.sdp,
              type: pc.localDescription.type,
            }}),
          }});
          const ans = await res.json();
          if (!res.ok) {{
            statusEl.textContent = 'Error: ' + JSON.stringify(ans);
            statusEl.className = 'bad';
            return;
          }}
          await pc.setRemoteDescription(ans);
          statusEl.textContent = 'Connected (waiting for video)…';
          statusEl.className = 'ok';
        }} catch (e) {{
          statusEl.textContent = 'Error: ' + e;
          statusEl.className = 'bad';
        }}
      }}
      start();
    </script>
  </body>
</html>"""
        return HTMLResponse(html)

    async def handle_offer(self, payload: dict[str, Any]) -> dict[str, Any]:
        from aiortc import RTCPeerConnection, RTCSessionDescription

        camera_id = str(payload.get("camera_id", "")).strip()
        sdp = payload.get("sdp")
        typ = payload.get("type")
        if not camera_id or not sdp or not typ:
            return {"error": "missing_fields", "required": ["camera_id", "sdp", "type"]}

        pc = RTCPeerConnection()
        self._pcs.add(pc)

        @pc.on("connectionstatechange")
        async def on_state_change():
            if pc.connectionState in ("failed", "closed", "disconnected"):
                try:
                    await pc.close()
                except Exception:
                    pass
                self._pcs.discard(pc)

        # Add a video track sourced from latest frames
        pc.addTrack(_LatestFrameVideoTrack(self._framehub, camera_id=camera_id))

        offer = RTCSessionDescription(sdp=sdp, type=typ)
        await pc.setRemoteDescription(offer)
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        # Wait for ICE gathering to complete (non-trickle), but don't block forever.
        await _wait_for_ice_complete(pc, timeout_s=2.0)

        return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}


async def _wait_for_ice_complete(pc, timeout_s: float) -> None:
    t0 = time.time()
    while True:
        if pc.iceGatheringState == "complete":
            return
        if (time.time() - t0) >= timeout_s:
            return
        await asyncio.sleep(0.05)


class _LatestFrameVideoTrack:
    """
    aiortc VideoStreamTrack that publishes the latest decoded frame from FrameHub.
    """

    kind = "video"

    def __init__(self, framehub: FrameHub, camera_id: str, fps: int = 15):
        from aiortc import VideoStreamTrack

        # Compose by delegation to keep aiortc happy about base class
        self._base = VideoStreamTrack()
        self._framehub = framehub
        self._camera_id = camera_id
        self._fps = max(1, int(fps))
        self._last_ts_ms: int | None = None

    async def recv(self):
        from av import VideoFrame

        # pacing
        await asyncio.sleep(1.0 / float(self._fps))

        lf = self._framehub.get(self._camera_id)
        if lf is None:
            # nothing yet; produce black frame
            import numpy as np

            img = np.zeros((480, 640, 3), dtype=np.uint8)
            vf = VideoFrame.from_ndarray(img, format="bgr24")
            vf.pts, vf.time_base = await self._base.next_timestamp()
            return vf

        img = lf.image
        vf = VideoFrame.from_ndarray(img, format="bgr24")
        vf.pts, vf.time_base = await self._base.next_timestamp()
        return vf


