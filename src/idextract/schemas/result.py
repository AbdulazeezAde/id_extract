from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from idextract.schemas.common import BoundingBox, Point
from idextract.schemas.document import DocumentMetadata, DocumentSide
from idextract.schemas.fields import ExtractedField
from idextract.schemas.quality import QualityReport
from idextract.schemas.timing import TimingReport


class ExtractionStatus(StrEnum):
    COMPLETED = "completed"
    PARTIAL = "partial"
    REJECTED = "rejected"
    FAILED = "failed"


class OCRToken(BaseModel):
    token_id: str
    text: str
    normalized_text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bounding_box: BoundingBox
    polygon: list[Point] = Field(default_factory=list)
    line_id: str | None = None
    reading_order: int | None = None
    script: str | None = None
    source_variant: str = "original"


class OCRLine(BaseModel):
    line_id: str
    text: str
    normalized_text: str
    token_ids: list[str]
    bounding_box: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    reading_order: int


class ExtractionResult(BaseModel):
    request_id: str
    status: ExtractionStatus
    document: DocumentMetadata
    fields: dict[str, ExtractedField | None] = Field(default_factory=dict)
    review_required: bool = False
    quality: QualityReport | None = None
    timing: TimingReport = Field(default_factory=TimingReport)
    warnings: list[str] = Field(default_factory=list)
    raw_ocr: list[OCRToken] | None = None
    error_code: str | None = None
    error_message: str | None = None


class DocumentExtractionResult(BaseModel):
    request_id: str
    status: ExtractionStatus
    document: DocumentMetadata
    fields: dict[str, ExtractedField | None] = Field(default_factory=dict)
    front: ExtractionResult | None = None
    back: ExtractionResult | None = None
    review_required: bool = False
    warnings: list[str] = Field(default_factory=list)


class CapabilityReport(BaseModel):
    package_version: str
    cpu_only: bool = True
    ocr_backends: list[str] = Field(default_factory=list)
    active_ocr_backend: str
    semantic_backends: list[str] = Field(default_factory=list)
    barcode_enabled: bool = False
    mrz_formats: list[str] = Field(default_factory=lambda: ["TD1", "TD2", "TD3"])
    ocr_language_packs: list[str] = Field(default_factory=lambda: ["multilingual"])


class SideResult(BaseModel):
    side: DocumentSide
    result: ExtractionResult
