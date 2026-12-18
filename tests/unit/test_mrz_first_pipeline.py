import numpy as np

from idextract.config import ExtractorConfig
from idextract.inference.pipeline import ExtractionPipeline
from idextract.ocr.base import OCRCropResult
from idextract.schemas.common import BoundingBox, Point
from idextract.schemas.result import OCRToken


class CropOnlyMRZOCR:
    name = "crop_only_mrz"

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def load(self) -> None:
        return None

    def warmup(self) -> None:
        return None

    def detect_and_recognize(
        self,
        image: np.ndarray,
        *,
        language_hint: str | None = None,
    ) -> list[OCRToken]:
        self.calls.append((int(image.shape[0]), int(image.shape[1])))
        return [
            _token(
                "P<UTOERISSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<<",
                0,
                0.12,
            ),
            _token(
                "L898902C36UTO7408122F1204159ZE184226B<<<<<<1",
                1,
                0.34,
            ),
        ]

    def recognize_crops(
        self,
        crops: list[np.ndarray],
        *,
        language_hint: str | None = None,
    ) -> list[OCRCropResult]:
        return [OCRCropResult(text="", confidence=0.0) for _ in crops]


def test_mrz_first_success_skips_full_page_ocr() -> None:
    image = np.indices((800, 1200)).sum(axis=0).astype(np.uint8)
    image = np.stack([image, image, image], axis=-1)
    backend = CropOnlyMRZOCR()
    pipeline = ExtractionPipeline(
        config=ExtractorConfig(
            ocr_backend="none",
            enable_mrz_first_ocr=True,
            skip_full_page_ocr_on_mrz_success=True,
            mrz_crop_max_side=1600,
            enable_semantic_matching=True,
        ),
        ocr_backend=backend,
    )

    result = pipeline.run(image)

    assert backend.calls == [(280, 1200)]
    assert result.document.has_mrz is True
    assert result.document.document_type == "PASSPORT"
    assert result.fields["surname"].normalized_value == "ERISSON"
    assert result.fields["document_number"].normalized_value == "L898902C3"


def _token(text: str, index: int, y1: float) -> OCRToken:
    y2 = y1 + 0.12
    return OCRToken(
        token_id=f"crop_{index}",
        text=text,
        normalized_text=text,
        confidence=0.98,
        bounding_box=BoundingBox(x1=0.05, y1=y1, x2=0.95, y2=y2),
        polygon=[
            Point(x=0.05, y=y1),
            Point(x=0.95, y=y1),
            Point(x=0.95, y=y2),
            Point(x=0.05, y=y2),
        ],
    )
