from __future__ import annotations

import re
from datetime import date

from dateutil import parser

MONTH_PATTERN = re.compile(
    r"\b\d{1,2}\s+[A-Za-z]{3,}\s+\d{2,4}\b"
    r"|\b[A-Za-z]{3,}\s+\d{1,2},?\s+\d{2,4}\b"
)
ISO_PATTERN = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
COMPACT_PATTERN = re.compile(r"\b\d{8}\b")
AMBIGUOUS_PATTERN = re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b")


def normalize_date(
    raw: str,
    *,
    mrz: bool = False,
    mrz_field: str | None = None,
) -> tuple[str | None, list[str]]:
    text = raw.strip()
    warnings: list[str] = []
    if ISO_PATTERN.fullmatch(text):
        return text, warnings
    if COMPACT_PATTERN.fullmatch(text):
        try:
            parsed = date(int(text[:4]), int(text[4:6]), int(text[6:8]))
        except ValueError:
            return None, ["invalid_date"]
        return parsed.isoformat(), warnings
    if mrz and re.fullmatch(r"\d{6}", text):
        year = _resolve_mrz_year(text[:2], mrz_field=mrz_field)
        try:
            return date(year, int(text[2:4]), int(text[4:6])).isoformat(), warnings
        except ValueError:
            return None, ["invalid_mrz_date"]
    if MONTH_PATTERN.fullmatch(text):
        try:
            return parser.parse(text, fuzzy=False, dayfirst=True).date().isoformat(), warnings
        except (ValueError, OverflowError):
            return None, ["invalid_date"]
    if AMBIGUOUS_PATTERN.fullmatch(text):
        day_first = parser.parse(text, dayfirst=True).date().isoformat()
        month_first = parser.parse(text, dayfirst=False).date().isoformat()
        if day_first != month_first:
            return None, ["ambiguous_numeric_date"]
        return day_first, warnings
    return None, ["unsupported_date_format"]


def _resolve_mrz_year(two_digit_year: str, *, mrz_field: str | None = None) -> int:
    yy = int(two_digit_year)
    if mrz_field in {"date_of_expiry", "date_of_issue"}:
        return 2000 + yy
    return 1900 + yy if yy > 30 else 2000 + yy


def find_date_candidates(text: str) -> list[str]:
    patterns = [ISO_PATTERN, MONTH_PATTERN, AMBIGUOUS_PATTERN, COMPACT_PATTERN]
    values: list[str] = []
    for pattern in patterns:
        values.extend(match.group(0) for match in pattern.finditer(text))
    return values
