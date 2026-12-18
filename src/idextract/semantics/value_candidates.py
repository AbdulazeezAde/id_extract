from __future__ import annotations

from idextract.schemas.result import OCRLine


def line_after(label_line: OCRLine, lines: list[OCRLine]) -> OCRLine | None:
    same_or_next = [
        line
        for line in lines
        if line.reading_order > label_line.reading_order
        and abs(line.bounding_box.x1 - label_line.bounding_box.x1) < 0.25
    ]
    return same_or_next[0] if same_or_next else None


def inline_value(label_text: str) -> str | None:
    if ":" not in label_text:
        return None
    _, value = label_text.split(":", 1)
    return value.strip() or None
