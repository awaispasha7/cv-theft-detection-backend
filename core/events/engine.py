from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from core.types import Event, Frame, Track


class EventPlugin(ABC):
    @abstractmethod
    def on_tracks(self, frame: Frame, tracks: list[Track]) -> Iterable[Event]:
        raise NotImplementedError


class EventEngine:
    def __init__(self, plugins: list[EventPlugin]):
        self._plugins = plugins

    def process(self, frame: Frame, tracks: list[Track]) -> list[Event]:
        events: list[Event] = []
        for p in self._plugins:
            for e in p.on_tracks(frame, tracks):
                events.append(e)
        return events


