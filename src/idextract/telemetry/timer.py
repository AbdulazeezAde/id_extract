from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager

from idextract.schemas.timing import StageTiming, TimingReport


class PipelineTimer:
    def __init__(self) -> None:
        self._stages: list[StageTiming] = []
        self._started = time.perf_counter()

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - started) * 1000.0
            self._stages.append(StageTiming(stage=stage, elapsed_ms=elapsed))

    def result(self) -> TimingReport:
        return TimingReport(
            stages=self._stages,
            total_ms=(time.perf_counter() - self._started) * 1000.0,
        )
