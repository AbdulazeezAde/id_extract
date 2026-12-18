from __future__ import annotations

from pydantic import BaseModel, Field


class StageTiming(BaseModel):
    stage: str
    elapsed_ms: float = Field(ge=0.0)


class TimingReport(BaseModel):
    stages: list[StageTiming] = Field(default_factory=list)
    total_ms: float = Field(default=0.0, ge=0.0)
