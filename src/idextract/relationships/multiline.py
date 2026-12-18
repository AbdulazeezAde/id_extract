from __future__ import annotations


def join_multiline(values: list[str]) -> str:
    return " ".join(value.strip() for value in values if value.strip())
