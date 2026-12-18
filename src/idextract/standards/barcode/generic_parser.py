from __future__ import annotations

import json
from urllib.parse import parse_qsl


def parse_payload(payload: str, *, max_size: int = 8192) -> dict[str, str]:
    if len(payload.encode("utf-8", errors="ignore")) > max_size:
        return {}
    text = payload.strip()
    if not text:
        return {}
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return {}
        return {
            str(key): str(value)
            for key, value in data.items()
            if isinstance(value, str | int | float)
        }
    if "=" in text and "&" in text:
        return {key: value for key, value in parse_qsl(text, keep_blank_values=False)}
    parsed: dict[str, str] = {}
    for line in text.splitlines():
        separator = ":" if ":" in line else "=" if "=" in line else None
        if separator:
            key, value = line.split(separator, 1)
            parsed[key.strip()] = value.strip()
    return parsed
