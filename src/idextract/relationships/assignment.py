from __future__ import annotations


def choose_best(candidates: list[tuple[str, float]]) -> str | None:
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[1])[0]
