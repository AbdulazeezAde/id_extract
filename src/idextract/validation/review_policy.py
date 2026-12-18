from __future__ import annotations

from idextract.config import ExtractorConfig
from idextract.schemas.fields import ExtractedField


def review_required(
    fields: dict[str, ExtractedField],
    document_confidence: float,
    config: ExtractorConfig,
) -> bool:
    if document_confidence < config.review_threshold:
        return True
    for field in fields.values():
        if field.validation.warnings or field.confidence < config.review_threshold:
            return True
    return False
