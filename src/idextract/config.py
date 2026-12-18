from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ExtractorConfig(BaseModel):
    device: Literal["cpu"] = "cpu"
    ocr_backend: Literal["paddle", "onnx", "none"] = "paddle"
    semantic_backend: Literal["onnx", "rules"] = "rules"

    max_file_size_mb: int = 15
    max_pixel_count: int = 20_000_000
    max_image_side: int = 1600
    minimum_image_side: int = 300

    confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    critical_field_threshold: float = Field(default=0.82, ge=0.0, le=1.0)
    review_threshold: float = Field(default=0.72, ge=0.0, le=1.0)

    enable_document_rectification: bool = True
    enable_quality_assessment: bool = True
    enable_mrz: bool = True
    enable_mrz_first_ocr: bool = True
    skip_full_page_ocr_on_mrz_success: bool = True
    mrz_crop_height_ratio: float = Field(default=0.35, ge=0.15, le=0.6)
    mrz_crop_max_side: int = Field(default=1600, ge=320, le=4000)
    enable_barcodes: bool = True
    enable_semantic_matching: bool = True
    enable_fallback_ocr: bool = True

    return_raw_ocr: bool = False
    return_debug_images: bool = False
    preserve_temporary_files: bool = False
    production_mode: bool = True

    intra_op_threads: int = 4
    inter_op_threads: int = 1

    language_hint: str | None = None
    country_hint: str | None = None
    document_type_hint: str | None = None

    @model_validator(mode="after")
    def validate_cpu_and_privacy(self) -> ExtractorConfig:
        if self.device != "cpu":
            msg = "Only CPU execution is supported."
            raise ValueError(msg)
        if self.production_mode and (self.return_debug_images or self.preserve_temporary_files):
            msg = "Debug image or temporary-file persistence is disabled in production mode."
            raise ValueError(msg)
        return self

    def with_hints(
        self,
        *,
        language_hint: str | None = None,
        country_hint: str | None = None,
        document_type_hint: str | None = None,
    ) -> ExtractorConfig:
        return self.model_copy(
            update={
                "language_hint": language_hint or self.language_hint,
                "country_hint": country_hint or self.country_hint,
                "document_type_hint": document_type_hint or self.document_type_hint,
            }
        )
