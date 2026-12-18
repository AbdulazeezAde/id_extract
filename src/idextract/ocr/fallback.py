from __future__ import annotations


def should_run_fallback(field_confidence: float, threshold: float) -> bool:
    return field_confidence < threshold
