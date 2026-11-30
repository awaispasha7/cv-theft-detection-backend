from __future__ import annotations

from abc import ABC, abstractmethod

from core.types import Detection, Frame, Pose, ReIdLink, Track


class Detector(ABC):
    @abstractmethod
    def detect(self, frame: Frame) -> list[Detection]:
        raise NotImplementedError

    def detect_batch(self, frames: list[Frame]) -> list[list[Detection]]:
        """One result list per frame. Detectors that can batch on the GPU override this."""
        return [self.detect(f) for f in frames]


class PoseEstimator(ABC):
    @abstractmethod
    def estimate(self, frame: Frame, tracks: list[Track]) -> dict[int, Pose]:
        """Poses for the given person tracks, keyed by track_id."""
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


