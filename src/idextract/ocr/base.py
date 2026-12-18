from __future__ import annotations

from typing import Protocol

import numpy as np
from pydantic import BaseModel, Field

from idextract.schemas.result import OCRToken


class OCRCropResult(BaseModel):
    text: str
    confidence: float = Field(ge=0.0, le=1.0)


class OCRBackend(Protocol):
    name: str

    def load(self) -> None: ...

    def warmup(self) -> None: ...

    def detect_and_recognize(
        self,
        image: np.ndarray,
        *,
        language_hint: str | None = None,
    ) -> list[OCRToken]: ...

    def recognize_crops(
        self,
        crops: list[np.ndarray],
        *,
        language_hint: str | None = None,
    ) -> list[OCRCropResult]: ...


class NoopOCRBackend:
    name = "none"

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
        return []

    def recognize_crops(
        self,
        crops: list[np.ndarray],
        *,
        language_hint: str | None = None,
    ) -> list[OCRCropResult]:
        return [OCRCropResult(text="", confidence=0.0) for _ in crops]
