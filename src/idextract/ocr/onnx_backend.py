from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, cast

import cv2
import numpy as np

from idextract.config import ExtractorConfig
from idextract.exceptions import ModelUnavailableError
from idextract.ocr.base import OCRCropResult
from idextract.ocr.token_normalizer import normalize_token_text
from idextract.runtime.model_manifest import resolve_model_dir, verify_manifest
from idextract.runtime.onnx_session import create_cpu_session
from idextract.schemas.common import BoundingBox, Point
from idextract.schemas.result import OCRToken

DET_MODEL_NAME = "PP-OCRv5_mobile_det_onnx"
REC_MODEL_NAME = "en_PP-OCRv5_mobile_rec_onnx"


class ONNXSession(Protocol):
    def get_inputs(self) -> list[Any]: ...

    def run(
        self,
        output_names: list[str] | None,
        input_feed: dict[str, np.ndarray],
    ) -> list[Any]: ...


SessionFactory = Callable[[str], ONNXSession]


class ONNXOCRBackend:
    name = "onnx_ocr_cpu"

    def __init__(
        self,
        config: ExtractorConfig,
        *,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self.config = config
        self._session_factory = session_factory or create_cpu_session
        self._det_session: ONNXSession | None = None
        self._rec_session: ONNXSession | None = None
        self._characters: list[str] = []

    def load(self) -> None:
        if self._det_session is not None and self._rec_session is not None:
            return
        verify_manifest()
        det_dir = _resolve_onnx_dir(DET_MODEL_NAME)
        rec_dir = _resolve_onnx_dir(REC_MODEL_NAME)
        det_path = det_dir / "model.onnx"
        rec_path = rec_dir / "model.onnx"
        if not det_path.exists() or not rec_path.exists():
            raise ModelUnavailableError(
                "ONNX OCR artifacts are missing. Export Paddle OCR models before using "
                "`ocr_backend='onnx'`."
            )
        self._characters = _load_character_dict(rec_dir)
        self._det_session = self._session_factory(str(det_path))
        self._rec_session = self._session_factory(str(rec_path))

    def warmup(self) -> None:
        self.load()

    def detect_and_recognize(
        self,
        image: np.ndarray,
        *,
        language_hint: str | None = None,
    ) -> list[OCRToken]:
        self.load()
        assert self._det_session is not None
        boxes = _detect_text_boxes(image, self._det_session, max_side=self.config.max_image_side)
        crops = [_crop_polygon(image, box) for box in boxes]
        recognized = self.recognize_crops(crops, language_hint=language_hint)
        height, width = int(image.shape[0]), int(image.shape[1])
        tokens: list[OCRToken] = []
        for index, (box, rec) in enumerate(zip(boxes, recognized, strict=False)):
            if not rec.text.strip():
                continue
            points = [
                Point(
                    x=max(0.0, min(1.0, float(x) / max(1, width))),
                    y=max(0.0, min(1.0, float(y) / max(1, height))),
                )
                for x, y in box.tolist()
            ]
            tokens.append(
                OCRToken(
                    token_id=f"onnx_{index:04d}",
                    text=rec.text,
                    normalized_text=normalize_token_text(rec.text).upper(),
                    confidence=rec.confidence,
                    bounding_box=BoundingBox(
                        x1=min(point.x for point in points),
                        y1=min(point.y for point in points),
                        x2=max(point.x for point in points),
                        y2=max(point.y for point in points),
                    ),
                    polygon=points,
                    source_variant="onnx",
                )
            )
        return tokens

    def recognize_crops(
        self,
        crops: list[np.ndarray],
        *,
        language_hint: str | None = None,
    ) -> list[OCRCropResult]:
        self.load()
        assert self._rec_session is not None
        results: list[OCRCropResult] = []
        for crop in crops:
            if crop.size == 0:
                results.append(OCRCropResult(text="", confidence=0.0))
                continue
            logits = _run_session(self._rec_session, _preprocess_recognition(crop))
            text, confidence = _decode_ctc(logits, self._characters)
            results.append(OCRCropResult(text=text, confidence=confidence))
        return results


def _resolve_onnx_dir(model_name: str) -> Path:
    try:
        return resolve_model_dir(model_name)
    except ModelUnavailableError as exc:
        raise ModelUnavailableError(
            f"Required ONNX OCR model is not registered: {model_name}. Run "
            "`scripts/export_paddle_ocr.py` on a supported platform first."
        ) from exc


def _detect_text_boxes(
    image: np.ndarray,
    session: ONNXSession,
    *,
    max_side: int,
) -> list[np.ndarray]:
    tensor, ratio_h, ratio_w = _preprocess_detection(image, max_side=max_side)
    output = _run_session(session, tensor)
    probability = _squeeze_probability_map(output)
    binary = (probability > 0.3).astype("uint8") * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[np.ndarray] = []
    for contour in contours[:1000]:
        if cv2.contourArea(contour) < 5:
            continue
        mask = np.zeros_like(binary)
        cv2.drawContours(mask, [contour], -1, (1,), -1)
        score = float(cv2.mean(probability, mask=mask)[0])
        if score < 0.6:
            continue
        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect).astype("float32")
        box[:, 0] /= max(ratio_w, 1e-6)
        box[:, 1] /= max(ratio_h, 1e-6)
        boxes.append(_order_points(box))
    return sorted(boxes, key=lambda item: (float(item[:, 1].mean()), float(item[:, 0].mean())))


def _preprocess_detection(
    image: np.ndarray,
    *,
    max_side: int,
) -> tuple[np.ndarray, float, float]:
    height, width = int(image.shape[0]), int(image.shape[1])
    scale = min(1.0, max_side / max(height, width))
    resized_h = max(32, int(round(height * scale / 32)) * 32)
    resized_w = max(32, int(round(width * scale / 32)) * 32)
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR).astype("float32") / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    normalized = (bgr - mean) / std
    tensor = normalized.transpose(2, 0, 1)[None, :, :, :].astype("float32")
    return tensor, resized_h / max(1, height), resized_w / max(1, width)


def _preprocess_recognition(crop: np.ndarray) -> np.ndarray:
    target_h = 48
    max_w = 320
    height, width = int(crop.shape[0]), int(crop.shape[1])
    ratio = width / max(1, height)
    resized_w = min(max_w, max(1, int(round(target_h * ratio))))
    resized = cv2.resize(crop, (resized_w, target_h), interpolation=cv2.INTER_LINEAR)
    bgr = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR).astype("float32") / 255.0
    normalized = (bgr - 0.5) / 0.5
    padded = np.zeros((target_h, max_w, 3), dtype=np.float32)
    padded[:, :resized_w, :] = normalized
    return padded.transpose(2, 0, 1)[None, :, :, :].astype("float32")


def _run_session(session: ONNXSession, tensor: np.ndarray) -> np.ndarray:
    inputs = session.get_inputs()
    if not inputs:
        raise ModelUnavailableError("ONNX OCR model has no inputs.")
    output = session.run(None, {str(inputs[0].name): tensor})[0]
    return np.asarray(output)


def _squeeze_probability_map(output: np.ndarray) -> np.ndarray:
    array = np.asarray(output)
    if array.ndim == 4:
        return cast(np.ndarray, array[0, 0].astype("float32"))
    if array.ndim == 3:
        return cast(np.ndarray, array[0].astype("float32"))
    if array.ndim == 2:
        return array.astype("float32")
    raise ModelUnavailableError(f"Unsupported ONNX detector output shape: {array.shape}.")


def _crop_polygon(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    ordered = _order_points(points.astype("float32"))
    width = max(
        1,
        int(
            max(
                float(np.linalg.norm(ordered[1] - ordered[0])),
                float(np.linalg.norm(ordered[2] - ordered[3])),
            )
        ),
    )
    height = max(
        1,
        int(
            max(
                float(np.linalg.norm(ordered[3] - ordered[0])),
                float(np.linalg.norm(ordered[2] - ordered[1])),
            )
        ),
    )
    target = np.asarray(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(ordered, target)
    return cv2.warpPerspective(image, matrix, (width, height))


def _order_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype="float32")
    summed = points.sum(axis=1)
    diff = np.diff(points, axis=1).reshape(-1)
    return np.asarray(
        [
            points[int(np.argmin(summed))],
            points[int(np.argmin(diff))],
            points[int(np.argmax(summed))],
            points[int(np.argmax(diff))],
        ],
        dtype="float32",
    )


def _decode_ctc(logits: np.ndarray, characters: list[str]) -> tuple[str, float]:
    array = np.asarray(logits)
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2:
        raise ModelUnavailableError(f"Unsupported ONNX recognizer output shape: {logits.shape}.")
    indices = array.argmax(axis=1)
    probabilities = array.max(axis=1)
    chars: list[str] = []
    confidences: list[float] = []
    previous = -1
    for index, probability in zip(indices.tolist(), probabilities.tolist(), strict=False):
        if index != 0 and index != previous:
            char_index = index - 1
            if 0 <= char_index < len(characters):
                chars.append(characters[char_index])
                confidences.append(float(probability))
        previous = index
    confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return "".join(chars), max(0.0, min(1.0, confidence))


def _load_character_dict(model_dir: Path) -> list[str]:
    metadata_path = model_dir / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        characters = metadata.get("character_dict")
        if isinstance(characters, list) and all(isinstance(item, str) for item in characters):
            return list(characters)
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise ModelUnavailableError(f"ONNX recognizer character metadata is missing: {model_dir}.")
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    postprocess = config.get("PostProcess", {})
    characters = postprocess.get("character_dict") if isinstance(postprocess, dict) else None
    if not isinstance(characters, list) or not all(isinstance(item, str) for item in characters):
        raise ModelUnavailableError(f"Invalid ONNX recognizer character metadata: {config_path}.")
    return list(characters)
