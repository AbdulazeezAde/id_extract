from __future__ import annotations

import uuid

from idextract.config import ExtractorConfig
from idextract.exceptions import IDExtractError
from idextract.inference.document_type import infer_document_type
from idextract.inference.field_assembler import extract_visual_fields
from idextract.inference.mrz_first import run_mrz_first_ocr
from idextract.inference.side import infer_side
from idextract.ocr.base import OCRBackend
from idextract.ocr.reading_order import build_reading_order
from idextract.preprocessing.boundary import detect_and_rectify
from idextract.preprocessing.image_loader import load_image
from idextract.preprocessing.quality import assess_quality
from idextract.schemas.document import DocumentMetadata
from idextract.schemas.fields import ExtractedField
from idextract.schemas.input import ImageInput
from idextract.schemas.result import ExtractionResult, ExtractionStatus, OCRLine, OCRToken
from idextract.standards.mrz.detector import detect_mrz_lines
from idextract.standards.mrz.parser import parse_mrz
from idextract.telemetry.timer import PipelineTimer
from idextract.validation.confidence import calculate_document_confidence
from idextract.validation.review_policy import review_required
from idextract.validation.source_reconciliation import fields_from_mrz, reconcile_fields


class ExtractionPipeline:
    def __init__(self, *, config: ExtractorConfig, ocr_backend: OCRBackend) -> None:
        self.config = config
        self.ocr_backend = ocr_backend

    def run(self, source: ImageInput) -> ExtractionResult:
        request_id = f"ext_{uuid.uuid4().hex[:12]}"
        timer = PipelineTimer()
        try:
            with timer.measure("input"):
                loaded = load_image(source, self.config)
            with timer.measure("preprocessing"):
                boundary = detect_and_rectify(loaded.image_rgb)
                quality = assess_quality(
                    boundary.document_image,
                    document_coverage=boundary.confidence,
                )
                quality.warnings.extend(boundary.warnings)
            if quality.overall_score < 0.18:
                return ExtractionResult(
                    request_id=request_id,
                    status=ExtractionStatus.REJECTED,
                    document=DocumentMetadata(),
                    quality=quality,
                    timing=timer.result(),
                    review_required=True,
                    warnings=[warning.code for warning in quality.warnings],
                    error_code="IMAGE_QUALITY_REJECTED",
                    error_message="Image quality prevents safe extraction.",
                )
            mrz = None
            tokens: list[OCRToken] = []
            lines: list[OCRLine] = []
            used_mrz_crop = False
            if self.config.enable_mrz and self.config.enable_mrz_first_ocr:
                with timer.measure("mrz_crop_ocr"):
                    mrz, tokens, lines = run_mrz_first_ocr(
                        boundary.document_image,
                        backend=self.ocr_backend,
                        height_ratio=self.config.mrz_crop_height_ratio,
                        max_side=self.config.mrz_crop_max_side,
                        language_hint=self.config.language_hint,
                    )
                    used_mrz_crop = mrz is not None
            if not (used_mrz_crop and self.config.skip_full_page_ocr_on_mrz_success):
                with timer.measure("ocr"):
                    tokens = self.ocr_backend.detect_and_recognize(
                        boundary.document_image,
                        language_hint=self.config.language_hint,
                    )
                with timer.measure("reading_order"):
                    lines = build_reading_order(tokens)
                with timer.measure("machine_readable"):
                    mrz = parse_mrz(detect_mrz_lines(lines)) if self.config.enable_mrz else None
            with timer.measure("semantic_extraction"):
                visual_fields = (
                    extract_visual_fields(lines)
                    if self.config.enable_semantic_matching and not used_mrz_crop
                    else {}
                )
            with timer.measure("reconciliation"):
                fields = reconcile_fields(visual_fields, fields_from_mrz(mrz))
            doc_type, type_confidence = infer_document_type(lines, mrz)
            document = DocumentMetadata(
                document_type=doc_type,
                issuing_country=mrz.issuing_country if mrz else None,
                side=infer_side(lines, mrz is not None, False),
                has_mrz=mrz is not None,
                has_barcode=False,
                confidence=calculate_document_confidence(
                    fields,
                    type_confidence,
                    quality.overall_score,
                ),
            )
            review = review_required(fields, document.confidence, self.config)
            status = _status(fields, review, self.config)
            return ExtractionResult(
                request_id=request_id,
                status=status,
                document=document,
                fields=dict(fields),
                review_required=review,
                quality=quality,
                timing=timer.result(),
                warnings=[warning.code for warning in quality.warnings],
                raw_ocr=tokens if self.config.return_raw_ocr else None,
            )
        except IDExtractError as exc:
            return ExtractionResult(
                request_id=request_id,
                status=(
                    ExtractionStatus.REJECTED
                    if exc.http_status < 500
                    else ExtractionStatus.FAILED
                ),
                document=DocumentMetadata(),
                timing=timer.result(),
                review_required=True,
                error_code=exc.error_code,
                error_message=exc.message,
            )
        except Exception as exc:
            return ExtractionResult(
                request_id=request_id,
                status=ExtractionStatus.FAILED,
                document=DocumentMetadata(),
                timing=timer.result(),
                review_required=True,
                error_code="UNEXPECTED_ERROR",
                error_message=str(exc),
            )


def _status(
    fields: dict[str, ExtractedField],
    review: bool,
    config: ExtractorConfig,
) -> ExtractionStatus:
    critical = {"full_name", "surname", "given_names", "date_of_birth", "document_number"}
    found_critical = critical.intersection(fields)
    if not fields:
        return ExtractionStatus.PARTIAL
    if review:
        return ExtractionStatus.PARTIAL
    if len(found_critical) >= 2 and all(
        field.confidence >= config.confidence_threshold for field in fields.values()
    ):
        return ExtractionStatus.COMPLETED
    return ExtractionStatus.PARTIAL
