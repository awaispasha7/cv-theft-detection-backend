from __future__ import annotations

import time


class Stopwatch:
    def __init__(self):
        self._t0 = time.perf_counter()

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0
