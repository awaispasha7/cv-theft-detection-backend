from __future__ import annotations

from dataclasses import dataclass

from core.types import Frame, Track


@dataclass(frozen=True)
class EscalationRequest:
    """
    Placeholder hook for on-demand heavy steps:
    - SAM2 mask refinement
    - MediaPipe Hands interaction confirmation
    """

    kind: str  # "sam2" | "hands"
    camera_id: str
    ts_ms: int
    tracks: list[Track]


class EscalationEngine:
    def request(self, req: EscalationRequest) -> None:
        # MVP: no-op. Later: enqueue for a sidecar worker.
        return


