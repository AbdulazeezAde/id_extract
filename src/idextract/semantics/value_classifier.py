from __future__ import annotations

from typing import Any

from idextract.parsers import (
    normalize_country,
    normalize_date,
    normalize_document_number,
    normalize_name,
    normalize_sex,
)


def normalize_field_value(field_id: str, raw: str) -> tuple[Any | None, list[str]]:
    if field_id in {"date_of_birth", "date_of_issue", "date_of_expiry"}:
        return normalize_date(raw)
    if field_id in {"surname", "given_names", "full_name", "middle_name"}:
        return normalize_name(raw), []
    if field_id in {"document_number", "personal_number"}:
        return normalize_document_number(raw), []
    if field_id in {"nationality", "issuing_country"}:
        return normalize_country(raw), []
    if field_id == "sex":
        return normalize_sex(raw), []
    return raw.strip() or None, []
