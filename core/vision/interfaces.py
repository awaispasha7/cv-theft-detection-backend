from __future__ import annotations

from abc import ABC, abstractmethod

from core.types import Detection, Frame, ReIdLink, Track


class Detector(ABC):
    @abstractmethod
    def detect(self, frame: Frame) -> list[Detection]:
        raise NotImplementedError


class Tracker(ABC):
    @abstractmethod
    def update(self, frame: Frame, detections: list[Detection]) -> list[Track]:
        raise NotImplementedError


class ReIdModel(ABC):
    @abstractmethod
    def link(self, frame: Frame, tracks: list[Track]) -> list[ReIdLink]:
        """Assign/refresh global IDs for person tracks (within/cross camera)."""
        raise NotImplementedError


