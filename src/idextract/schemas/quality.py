from __future__ import annotations

from pydantic import BaseModel, Field


class QualityWarning(BaseModel):
    code: str
    message: str
    severity: str = "warning"


class QualityReport(BaseModel):
    overall_score: float = Field(ge=0.0, le=1.0)
    blur_score: float = Field(ge=0.0, le=1.0)
    glare_score: float = Field(ge=0.0, le=1.0)
    exposure_score: float = Field(ge=0.0, le=1.0)
    contrast_score: float = Field(ge=0.0, le=1.0)
    document_coverage: float = Field(ge=0.0, le=1.0)
    cropped_edges: bool = False
    warnings: list[QualityWarning] = Field(default_factory=list)
