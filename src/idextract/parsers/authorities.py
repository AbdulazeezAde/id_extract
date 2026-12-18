from __future__ import annotations


def normalize_authority(raw: str) -> str | None:
    value = " ".join(raw.strip().split())
    return value.upper() if value else None
