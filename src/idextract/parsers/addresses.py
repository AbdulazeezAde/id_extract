from __future__ import annotations


def normalize_address(raw: str) -> str | None:
    value = " ".join(raw.strip().split())
    return value or None
