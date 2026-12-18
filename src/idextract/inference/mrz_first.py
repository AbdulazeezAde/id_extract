from __future__ import annotations

import numpy as np
from PIL import Image

from idextract.ocr.base import OCRBackend
from idextract.ocr.reading_order import build_reading_order
from idextract.ocr.token_normalizer import normalize_token_text
from idextract.schemas.common import BoundingBox, Point
from idextract.schemas.mrz import MRZResult
from idextract.schemas.result import OCRLine, OCRToken
from idextract.standards.mrz.detector import detect_mrz_lines
from idextract.standards.mrz.parser import parse_mrz


def crop_mrz_region(
    image: np.ndarray,
    *,
    height_ratio: float,
    max_side: int | None = None,
) -> tuple[np.ndarray, float]:
    height = int(image.shape[0])
    crop_start_y = max(0, min(height - 1, int(height * (1.0 - height_ratio))))
    crop = image[crop_start_y:height, :, :]
    if max_side is not None:
        crop = _resize_to_max_side(crop, max_side=max_side)
    return crop, crop_start_y / max(1, height)


def run_mrz_first_ocr(
    image: np.ndarray,
    *,
    backend: OCRBackend,
    height_ratio: float,
    max_side: int,
    language_hint: str | None,
) -> tuple[MRZResult | None, list[OCRToken], list[OCRLine]]:
    crop, offset_y = crop_mrz_region(
        image,
        height_ratio=height_ratio,
        max_side=max_side,
    )
    crop_tokens = backend.detect_and_recognize(crop, language_hint=language_hint)
    tokens = _project_crop_tokens(crop_tokens, offset_y=offset_y, scale_y=1.0 - offset_y)
    lines = build_reading_order(tokens)
    return parse_mrz(detect_mrz_lines(lines)), tokens, lines


def _project_crop_tokens(
    tokens: list[OCRToken],
    *,
    offset_y: float,
    scale_y: float,
) -> list[OCRToken]:
    projected: list[OCRToken] = []
    for index, token in enumerate(tokens):
        box = token.bounding_box
        polygon = [
            Point(x=point.x, y=_project_y(point.y, offset_y=offset_y, scale_y=scale_y))
            for point in token.polygon
        ]
        projected.append(
            OCRToken(
                token_id=f"mrz_crop_{index:04d}",
                text=token.text,
                normalized_text=normalize_token_text(token.text).upper(),
                confidence=token.confidence,
                bounding_box=BoundingBox(
                    x1=box.x1,
                    y1=_project_y(box.y1, offset_y=offset_y, scale_y=scale_y),
                    x2=box.x2,
                    y2=_project_y(box.y2, offset_y=offset_y, scale_y=scale_y),
                ),
                polygon=polygon,
                source_variant="mrz_crop",
            )
        )
    return projected


def _project_y(value: float, *, offset_y: float, scale_y: float) -> float:
    return max(0.0, min(1.0, offset_y + value * scale_y))


def _resize_to_max_side(image: np.ndarray, *, max_side: int) -> np.ndarray:
    height, width = int(image.shape[0]), int(image.shape[1])
    longest = max(height, width)
    if longest <= max_side:
        return image
    scale = max_side / longest
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BILINEAR))
