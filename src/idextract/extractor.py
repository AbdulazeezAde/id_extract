from __future__ import annotations

import uuid

from idextract.config import ExtractorConfig
from idextract.inference.pipeline import ExtractionPipeline
from idextract.ocr.base import NoopOCRBackend, OCRBackend
from idextract.ocr.onnx_backend import ONNXOCRBackend
from idextract.ocr.paddle_backend import PaddleOCRCPUBackend
from idextract.runtime.capabilities import get_capabilities
from idextract.schemas.document import DocumentMetadata, DocumentSide
from idextract.schemas.fields import ExtractedField
from idextract.schemas.input import ImageInput
from idextract.schemas.result import (
    CapabilityReport,
    DocumentExtractionResult,
    ExtractionResult,
    ExtractionStatus,
)
from idextract.semantics.embedding_cache import DEFAULT_EMBEDDING_CACHE


class IDExtractor:
    def __init__(self, config: ExtractorConfig | None = None) -> None:
        self.config = config or ExtractorConfig()
        self.ocr_backend = self._build_ocr_backend(self.config)
        self.pipeline = ExtractionPipeline(config=self.config, ocr_backend=self.ocr_backend)

    def extract(
        self,
        image: ImageInput,
        *,
        language_hint: str | None = None,
        country_hint: str | None = None,
        document_type_hint: str | None = None,
    ) -> ExtractionResult:
        config = self.config.with_hints(
            language_hint=language_hint,
            country_hint=country_hint,
            document_type_hint=document_type_hint,
        )
        return ExtractionPipeline(config=config, ocr_backend=self.ocr_backend).run(image)

    def extract_document(
        self,
        *,
        front: ImageInput | None = None,
        back: ImageInput | None = None,
        language_hint: str | None = None,
        country_hint: str | None = None,
        document_type_hint: str | None = None,
    ) -> DocumentExtractionResult:
        if front is None and back is None:
            return DocumentExtractionResult(
                request_id=f"extdoc_{uuid.uuid4().hex[:12]}",
                status=ExtractionStatus.REJECTED,
                document=DocumentMetadata(side=DocumentSide.FRONT_AND_BACK),
                review_required=True,
                warnings=["At least one side is required."],
            )
        front_result = (
            self.extract(
                front,
                language_hint=language_hint,
                country_hint=country_hint,
                document_type_hint=document_type_hint,
            )
            if front is not None
            else None
        )
        back_result = (
            self.extract(
                back,
                language_hint=language_hint,
                country_hint=country_hint,
                document_type_hint=document_type_hint,
            )
            if back is not None
            else None
        )
        fields: dict[str, ExtractedField | None] = {}
        for result in [front_result, back_result]:
            if result:
                for key, field in result.fields.items():
                    current = fields.get(key)
                    if field and (current is None or field.confidence > current.confidence):
                        fields[key] = field
        status = _merge_status(front_result, back_result)
        return DocumentExtractionResult(
            request_id=f"extdoc_{uuid.uuid4().hex[:12]}",
            status=status,
            document=DocumentMetadata(side=DocumentSide.FRONT_AND_BACK),
            fields=fields,
            front=front_result,
            back=back_result,
            review_required=any(
                result.review_required for result in [front_result, back_result] if result
            ),
            warnings=[
                warning
                for result in [front_result, back_result]
                if result
                for warning in result.warnings
            ],
        )

    def capabilities(self) -> CapabilityReport:
        return get_capabilities(self.config)

    def warmup(self) -> None:
        self.ocr_backend.warmup()
        DEFAULT_EMBEDDING_CACHE.load()

    @staticmethod
    def _build_ocr_backend(config: ExtractorConfig) -> OCRBackend:
        if config.ocr_backend == "paddle":
            return PaddleOCRCPUBackend(config)
        if config.ocr_backend == "onnx":
            return ONNXOCRBackend(config)
        return NoopOCRBackend()


def _merge_status(
    front: ExtractionResult | None,
    back: ExtractionResult | None,
) -> ExtractionStatus:
    statuses = [result.status for result in [front, back] if result]
    if not statuses:
        return ExtractionStatus.REJECTED
    if any(status == ExtractionStatus.FAILED for status in statuses):
        return ExtractionStatus.FAILED
    if all(status == ExtractionStatus.COMPLETED for status in statuses):
        return ExtractionStatus.COMPLETED
    if any(status in {ExtractionStatus.COMPLETED, ExtractionStatus.PARTIAL} for status in statuses):
        return ExtractionStatus.PARTIAL
    return ExtractionStatus.REJECTED
