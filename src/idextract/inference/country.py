from __future__ import annotations

from idextract.parsers.countries import normalize_country
from idextract.schemas.mrz import MRZResult


def infer_country(mrz: MRZResult | None, field_value: str | None = None) -> str | None:
    if mrz and mrz.issuing_country:
        return normalize_country(mrz.issuing_country) or mrz.issuing_country
    if field_value:
        return normalize_country(field_value)
    return None
