from __future__ import annotations

from pydantic import BaseModel, Field


class MRZCheckDigit(BaseModel):
    field: str
    expected: str
    actual: str
    valid: bool


class MRZResult(BaseModel):
    format: str
    raw_lines: list[str]
    document_type: str | None = None
    issuing_country: str | None = None
    document_number: str | None = None
    date_of_birth: str | None = None
    sex: str | None = None
    date_of_expiry: str | None = None
    nationality: str | None = None
    surname: str | None = None
    given_names: str | None = None
    optional_data: str | None = None
    checks: list[MRZCheckDigit] = Field(default_factory=list)
    composite_check_valid: bool | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
