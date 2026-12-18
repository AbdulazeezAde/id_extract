from __future__ import annotations

import os
from typing import Any

import numpy as np

from idextract.config import ExtractorConfig
from idextract.exceptions import ModelUnavailableError
from idextract.ocr.base import OCRCropResult
from idextract.ocr.token_normalizer import normalize_token_text
from idextract.runtime.model_manifest import resolve_model_dir, verify_manifest
from idextract.schemas.common import BoundingBox, Point
from idextract.schemas.result import OCRToken


class PaddleOCRCPUBackend:
    name = "paddleocr_cpu"

    def __init__(self, config: ExtractorConfig):
        self.config = config
        self._pipeline: Any | None = None

    def load(self) -> None:
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        verify_manifest()
        try:
            from paddleocr import PaddleOCR  # type: ignore[import-untyped]
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ModelUnavailableError("PaddleOCR is not installed.") from exc
        try:
            self._pipeline = PaddleOCR(**self._paddle_kwargs())
        except TypeError:
            self._pipeline = PaddleOCR(use_gpu=False, show_log=False)

    def warmup(self) -> None:
        if self._pipeline is None:
            self.load()

    def detect_and_recognize(
        self,
        image: np.ndarray,
        *,
        language_hint: str | None = None,
    ) -> list[OCRToken]:
        if self._pipeline is None:
            self.load()
        assert self._pipeline is not None
        raw_result = self._pipeline.predict(image)
        return adapt_paddle_result(raw_result, image_shape=image.shape)

    def recognize_crops(
        self,
        crops: list[np.ndarray],
        *,
        language_hint: str | None = None,
    ) -> list[OCRCropResult]:
        if self._pipeline is None:
            self.load()
        assert self._pipeline is not None
        results: list[OCRCropResult] = []
        for crop in crops:
            tokens = adapt_paddle_result(self._pipeline.predict(crop), image_shape=crop.shape)
            text = " ".join(token.text for token in tokens).strip()
            confidence = (
                sum(token.confidence for token in tokens) / len(tokens) if tokens else 0.0
            )
            results.append(OCRCropResult(text=text, confidence=confidence))
        return results

    def _paddle_kwargs(self) -> dict[str, object]:
        kwargs: dict[str, object] = {
            "device": "cpu",
            "enable_mkldnn": False,
            "cpu_threads": self.config.intra_op_threads,
            "text_det_limit_side_len": self.config.max_image_side,
            "text_recognition_batch_size": 1,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
        }
        if self.config.language_hint in {None, "en", "english"}:
            kwargs["text_detection_model_name"] = "PP-OCRv5_mobile_det"
            kwargs["text_detection_model_dir"] = str(resolve_model_dir("PP-OCRv5_mobile_det"))
            kwargs["text_recognition_model_name"] = "en_PP-OCRv5_mobile_rec"
            kwargs["text_recognition_model_dir"] = str(resolve_model_dir("en_PP-OCRv5_mobile_rec"))
        else:
            kwargs["lang"] = self.config.language_hint
        return kwargs


def adapt_paddle_result(raw_result: Any, *, image_shape: tuple[int, ...]) -> list[OCRToken]:
    height, width = int(image_shape[0]), int(image_shape[1])
    if width <= 0 or height <= 0:
        return []

    records = _flatten_result(raw_result)
    tokens: list[OCRToken] = []
    for index, record in enumerate(records):
        parsed = _parse_record(record)
        if parsed is None:
            continue
        polygon, text, confidence = parsed
        if not text.strip():
            continue
        points = _normalize_polygon(polygon, width=width, height=height)
        if not points:
            continue
        box = _box_from_points(points)
        tokens.append(
            OCRToken(
                token_id=f"ocr_{index:04d}",
                text=text,
                normalized_text=normalize_token_text(text).upper(),
                confidence=max(0.0, min(1.0, float(confidence))),
                bounding_box=box,
                polygon=points,
                source_variant="original",
            )
        )
    return tokens


def _flatten_result(raw_result: Any) -> list[Any]:
    if raw_result is None:
        return []
    if isinstance(raw_result, dict):
        return _records_from_mapping(raw_result)
    if hasattr(raw_result, "to_dict"):
        return _flatten_result(raw_result.to_dict())
    if isinstance(raw_result, list):
        records: list[Any] = []
        for item in raw_result:
            if isinstance(item, dict) or hasattr(item, "to_dict"):
                mapped = item.to_dict() if hasattr(item, "to_dict") else item
                records.extend(_records_from_mapping(mapped))
            elif _looks_like_legacy_record(item):
                records.append(item)
            elif isinstance(item, list):
                records.extend(_flatten_result(item))
        return records
    return []


def _records_from_mapping(result: dict[str, Any]) -> list[dict[str, Any]]:
    texts = _first_present(result, "rec_texts", "texts", "text")
    scores = _first_present(result, "rec_scores", "scores", "score")
    polygons = _first_present(result, "rec_polys", "dt_polys", "rec_boxes", "dt_boxes", "boxes")
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, list) or polygons is None:
        return []
    if isinstance(scores, int | float):
        scores = [scores]
    if scores is None:
        scores = [0.0] * len(texts)
    return [
        {
            "polygon": polygon,
            "text": text,
            "confidence": scores[index] if index < len(scores) else 0.0,
        }
        for index, (text, polygon) in enumerate(zip(texts, polygons, strict=False))
    ]


def _first_present(result: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in result and result[key] is not None:
            return result[key]
    return None


def _looks_like_legacy_record(record: Any) -> bool:
    return (
        isinstance(record, (list, tuple))
        and len(record) >= 2
        and isinstance(record[1], (list, tuple))
    )


def _parse_record(record: Any) -> tuple[Any, str, float] | None:
    if isinstance(record, dict):
        polygon = _first_present(record, "polygon", "box", "points")
        text = record.get("text")
        confidence = record.get("confidence", 0.0)
        if polygon is None or text is None:
            return None
        return polygon, str(text), float(confidence)
    if _looks_like_legacy_record(record):
        polygon = record[0]
        recognition = record[1]
        if len(recognition) < 2:
            return None
        return polygon, str(recognition[0]), float(recognition[1])
    return None


def _normalize_polygon(polygon: Any, *, width: int, height: int) -> list[Point]:
    array = np.asarray(polygon, dtype=float)
    if array.ndim == 1 and array.size == 4:
        x1, y1, x2, y2 = array.tolist()
        array = np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float)
    if array.ndim != 2 or array.shape[1] != 2:
        return []
    return [
        Point(
            x=max(0.0, min(1.0, float(x) / width)),
            y=max(0.0, min(1.0, float(y) / height)),
        )
        for x, y in array.tolist()
    ]


def _box_from_points(points: list[Point]) -> BoundingBox:
    return BoundingBox(
        x1=min(point.x for point in points),
        y1=min(point.y for point in points),
        x2=max(point.x for point in points),
        y2=max(point.y for point in points),
    )
