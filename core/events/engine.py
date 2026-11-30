from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from core.types import Event, Frame, Observation, Track


class EventPlugin(ABC):
    @abstractmethod
    def on_tracks(self, frame: Frame, tracks: list[Track]) -> Iterable[Event]:
        raise NotImplementedError

    def on_observation(self, obs: Observation) -> Iterable[Event]:
        """Plugins that use poses / shelf changes override this; the rest only see tracks."""
        return self.on_tracks(obs.frame, obs.tracks)


class EventEngine:
    def __init__(self, plugins: list[EventPlugin]):
        self._plugins = plugins

    def process(self, frame: Frame, tracks: list[Track]) -> list[Event]:
        return self.process_observation(Observation(frame=frame, tracks=tracks))

    def process_observation(self, obs: Observation) -> list[Event]:
        events: list[Event] = []
        for p in self._plugins:
            events.extend(p.on_observation(obs))
        return events
