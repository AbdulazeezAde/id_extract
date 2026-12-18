from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from idextract.schemas.common import BoundingBox


class FieldSource(StrEnum):
    VISUAL_ZONE = "visual_zone"
    MRZ = "mrz"
    BARCODE = "barcode"
    QR_CODE = "qr_code"
    DERIVED = "derived"


class FieldValidation(BaseModel):
    valid: bool
    checks: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class FieldAlternative(BaseModel):
    value: Any
    confidence: float = Field(ge=0.0, le=1.0)
    source: FieldSource
    reason: str


class ExtractedField(BaseModel):
    value: Any | None
    raw_value: str | None
    normalized_value: Any | None
    confidence: float = Field(ge=0.0, le=1.0)
    source: FieldSource
    bounding_box: BoundingBox | None = None
    token_ids: list[str] = Field(default_factory=list)
    validation: FieldValidation
    alternatives: list[FieldAlternative] = Field(default_factory=list)
