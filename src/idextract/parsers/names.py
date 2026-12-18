from __future__ import annotations


def normalize_name(raw: str) -> str | None:
    value = " ".join(raw.strip().split())
    if not value or any(char.isdigit() for char in value):
        return None
    return value.upper()
