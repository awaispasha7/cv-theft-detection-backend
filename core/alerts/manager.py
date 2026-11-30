from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from core.types import Alert, Event

_RANK = {"low": 0, "medium": 1, "high": 2}
_KEEP = 1000


@dataclass(frozen=True)
class AlertsConfig:
    cooldown_s: float = 60.0
    min_severity: str = "medium"


class AlertManager:
    def __init__(self, cfg: AlertsConfig = AlertsConfig()):
        self.cfg = cfg
        self._alerts: deque[Alert] = deque(maxlen=_KEEP)
        self._open: dict[tuple, Alert] = {}
        self._n = 0

    def offer(self, event: Event) -> Alert | None:
        sev = event.payload.get("severity")
        if sev is None:
            return None
        if sev not in _RANK:
            sev = "low"
        if _RANK[sev] < _RANK.get(self.cfg.min_severity, 0):
            return None
        key = (event.type, event.subject_id if event.subject_id is not None else event.camera_id)
        a = self._open.get(key)
        if a is not None and event.ts_ms - a.last_ts_ms <= self.cfg.cooldown_s * 1000:
            a.count += 1
            a.last_ts_ms = max(a.last_ts_ms, event.ts_ms)
            if event.camera_id not in a.payload["cameras"]:
                a.payload["cameras"].append(event.camera_id)
            if _RANK[sev] > _RANK[a.severity]:
                a.severity = a.payload["severity"] = sev
                return a
            return None
        self._n += 1
        payload = dict(event.payload)
        payload["cameras"] = [event.camera_id]
        a = Alert(f"a_{self._n:06d}", event.type, sev, event.ts_ms, event.ts_ms,
                  event.camera_id, event.subject_id, 1, payload)
        self._alerts.append(a)
        self._open[key] = a
        if len(self._open) > 2 * _KEEP:  # drop keys of alerts already evicted from history
            live = {id(x) for x in self._alerts}
            self._open = {k: v for k, v in self._open.items() if id(v) in live}
        return a

    def recent(self, limit: int = 100) -> list[Alert]:
        return list(self._alerts)[-limit:] if limit > 0 else []
