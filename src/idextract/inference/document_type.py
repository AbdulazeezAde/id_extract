from __future__ import annotations

from idextract.schemas.document import DocumentType
from idextract.schemas.mrz import MRZResult
from idextract.schemas.result import OCRLine


def infer_document_type(lines: list[OCRLine], mrz: MRZResult | None) -> tuple[DocumentType, float]:
    if mrz and mrz.format == "TD3":
        return DocumentType.PASSPORT, 0.9
    text = " ".join(line.normalized_text for line in lines)
    if "PASSPORT" in text:
        return DocumentType.PASSPORT, 0.75
    if "DRIVING" in text or "DRIVER" in text or "LICENCE" in text or "LICENSE" in text:
        return DocumentType.DRIVING_LICENCE, 0.7
    if "VOTER" in text:
        return DocumentType.VOTER_CARD, 0.7
    if "NATIONAL" in text and "IDENT" in text:
        return DocumentType.NATIONAL_ID, 0.7
    return DocumentType.UNKNOWN, 0.0
