from __future__ import annotations

from pydantic import BaseModel, Field


class TransformMetadata(BaseModel):
    original_width: int
    original_height: int
    rectified_width: int
    rectified_height: int
    perspective_matrix: list[list[float]] = Field(default_factory=list)
    inverse_perspective_matrix: list[list[float]] = Field(default_factory=list)
    rotation_applied: int = 0
    rectification_confidence: float = 0.0
    warnings: list[str] = Field(default_factory=list)
