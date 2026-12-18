from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class DocumentType(StrEnum):
    UNKNOWN = "UNKNOWN"
    NATIONAL_ID = "NATIONAL_ID"
    PASSPORT = "PASSPORT"
    DRIVING_LICENCE = "DRIVING_LICENCE"
    RESIDENCE_PERMIT = "RESIDENCE_PERMIT"
    VOTER_CARD = "VOTER_CARD"
    EMPLOYEE_ID = "EMPLOYEE_ID"
    STUDENT_ID = "STUDENT_ID"
    OTHER_ID = "OTHER_ID"


class DocumentSide(StrEnum):
    UNKNOWN = "UNKNOWN"
    FRONT = "FRONT"
    BACK = "BACK"
    FRONT_AND_BACK = "FRONT_AND_BACK"


class DocumentMetadata(BaseModel):
    document_type: DocumentType = DocumentType.UNKNOWN
    issuing_country: str | None = None
    side: DocumentSide = DocumentSide.UNKNOWN
    has_mrz: bool = False
    has_barcode: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
