from __future__ import annotations

from idextract.schemas.fields import ExtractedField


def calculate_document_confidence(
    fields: dict[str, ExtractedField],
    metadata_confidence: float,
    quality_score: float,
) -> float:
    if not fields:
        return min(metadata_confidence, quality_score)
    field_score = sum(field.confidence for field in fields.values()) / len(fields)
    return max(0.0, min(1.0, 0.6 * field_score + 0.2 * metadata_confidence + 0.2 * quality_score))
