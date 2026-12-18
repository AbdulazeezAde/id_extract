from __future__ import annotations

from idextract.schemas.fields import ExtractedField, FieldSource, FieldValidation
from idextract.schemas.result import OCRLine
from idextract.semantics.label_candidates import label_candidates
from idextract.semantics.value_candidates import inline_value, line_after
from idextract.semantics.value_classifier import normalize_field_value


def extract_visual_fields(lines: list[OCRLine]) -> dict[str, ExtractedField]:
    fields: dict[str, ExtractedField] = {}
    for label_line, field_id, label_score in label_candidates(lines):
        raw = inline_value(label_line.text)
        value_line = label_line
        if raw is None:
            next_line = line_after(label_line, lines)
            if next_line is None:
                continue
            value_line = next_line
            raw = next_line.text
        normalized, warnings = normalize_field_value(field_id, raw)
        if normalized is None:
            continue
        confidence = min(0.92, max(0.35, label_score * value_line.confidence))
        fields[field_id] = ExtractedField(
            value=normalized,
            raw_value=raw,
            normalized_value=normalized,
            confidence=confidence,
            source=FieldSource.VISUAL_ZONE,
            bounding_box=value_line.bounding_box,
            token_ids=value_line.token_ids,
            validation=FieldValidation(
                valid=not warnings,
                checks=["visual_label_value"],
                warnings=warnings,
            ),
        )
    return fields
