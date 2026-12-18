from __future__ import annotations

import unicodedata


def normalize_token_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return " ".join(normalized.strip().split())
