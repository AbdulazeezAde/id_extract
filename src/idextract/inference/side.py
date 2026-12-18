from __future__ import annotations

from idextract.schemas.document import DocumentSide
from idextract.schemas.result import OCRLine


def infer_side(lines: list[OCRLine], has_mrz: bool, has_barcode: bool) -> DocumentSide:
    text = " ".join(line.normalized_text for line in lines)
    if has_mrz or has_barcode or "ADDRESS" in text:
        return DocumentSide.BACK
    if lines:
        return DocumentSide.FRONT
    return DocumentSide.UNKNOWN
