from __future__ import annotations

SEX_ALIASES = {
    "M": "M",
    "MALE": "M",
    "F": "F",
    "FEMALE": "F",
    "X": "X",
    "U": "U",
    "UNKNOWN": "U",
    "UNSPECIFIED": "U",
}


def normalize_sex(raw: str) -> str | None:
    return SEX_ALIASES.get(raw.strip().upper())
