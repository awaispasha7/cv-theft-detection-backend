from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class PerfBudget:
    target_fps: int
    # per-frame budget in ms (rough): 1000/fps
    budget_ms: float


class AdaptiveSkipper:
    """
    Very simple performance guard:
    - If processing time exceeds budget, increase skip factor.
    - If under budget for a while, reduce skip factor.

    This is per-process MVP. Later: per-camera + GPU queue-based scheduling.
    """

    def __init__(self, budget: PerfBudget):
        self.budget = budget
        self.skip = 0  # 0 means no skipping, 1 means skip every other, etc.
        self._under_budget_streak = 0
        self._counter = 0

    def should_process(self) -> bool:
        self._counter += 1
        if self.skip <= 0:
            return True
        return (self._counter % (self.skip + 1)) == 0

    def observe_ms(self, dt_ms: float) -> None:
        if dt_ms > (self.budget.budget_ms * 1.25):
            self.skip = min(self.skip + 1, 5)
            self._under_budget_streak = 0
        elif dt_ms < (self.budget.budget_ms * 0.75):
            self._under_budget_streak += 1
            if self._under_budget_streak >= 20:
                self.skip = max(self.skip - 1, 0)
                self._under_budget_streak = 0
        else:
            self._under_budget_streak = 0


class Stopwatch:
    def __init__(self):
        self._t0 = time.perf_counter()

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0


