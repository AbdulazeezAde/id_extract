from __future__ import annotations

import re

DOC_NUMBER_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9 <-]{3,30}$", re.IGNORECASE)


def normalize_document_number(raw: str) -> str | None:
    value = raw.strip().replace(" ", "")
    if not DOC_NUMBER_PATTERN.match(value):
        return None
    if re.fullmatch(r"\d{4}[-/.]?\d{2}[-/.]?\d{2}", value):
        return None
    return value.upper()
