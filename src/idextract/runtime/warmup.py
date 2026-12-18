from __future__ import annotations

from idextract.ocr.base import OCRBackend


def warmup_backend(backend: OCRBackend) -> None:
    backend.warmup()
