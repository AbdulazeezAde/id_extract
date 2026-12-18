from __future__ import annotations

from typing import Any

from idextract.schemas.fields import ExtractedField, FieldAlternative, FieldSource, FieldValidation
from idextract.schemas.mrz import MRZResult


def _mrz_field(value: Any, raw: str | None, confidence: float) -> ExtractedField:
    return ExtractedField(
        value=value,
        raw_value=raw,
        normalized_value=value,
        confidence=confidence,
        source=FieldSource.MRZ,
        validation=FieldValidation(valid=True, checks=["mrz_fixed_position"], warnings=[]),
    )


def fields_from_mrz(mrz: MRZResult | None) -> dict[str, ExtractedField]:
    if mrz is None:
        return {}
    fields: dict[str, ExtractedField] = {}
    mapping = {
        "surname": mrz.surname,
        "given_names": mrz.given_names,
        "date_of_birth": mrz.date_of_birth,
        "sex": mrz.sex,
        "date_of_expiry": mrz.date_of_expiry,
        "nationality": mrz.nationality,
        "document_number": mrz.document_number,
        "issuing_country": mrz.issuing_country,
    }
    for key, value in mapping.items():
        if value:
            fields[key] = _mrz_field(value, str(value), mrz.confidence)
    return fields


def reconcile_fields(
    visual: dict[str, ExtractedField],
    machine_readable: dict[str, ExtractedField],
) -> dict[str, ExtractedField]:
    result = dict(visual)
    for key, mrz_field in machine_readable.items():
        existing = result.get(key)
        if existing is None or mrz_field.confidence > existing.confidence:
            if existing and existing.normalized_value != mrz_field.normalized_value:
                mrz_field.alternatives.append(
                    FieldAlternative(
                        value=existing.normalized_value,
                        confidence=existing.confidence,
                        source=existing.source,
                        reason="visual_mrz_conflict",
                    )
                )
            result[key] = mrz_field
        elif existing.normalized_value != mrz_field.normalized_value:
            existing.validation.warnings.append("machine_readable_conflict")
            existing.alternatives.append(
                FieldAlternative(
                    value=mrz_field.normalized_value,
                    confidence=mrz_field.confidence,
                    source=mrz_field.source,
                    reason="machine_readable_conflict",
                )
            )
    return result
