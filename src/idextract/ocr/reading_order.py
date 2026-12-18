from __future__ import annotations

from idextract.schemas.common import clamp_box
from idextract.schemas.result import OCRLine, OCRToken


def build_reading_order(tokens: list[OCRToken]) -> list[OCRLine]:
    sorted_tokens = sorted(
        tokens,
        key=lambda token: (
            round(token.bounding_box.center_y, 2),
            token.bounding_box.x1,
        ),
    )
    lines: list[list[OCRToken]] = []
    for token in sorted_tokens:
        placed = False
        for line in lines:
            ref = line[0].bounding_box
            overlap = min(ref.y2, token.bounding_box.y2) - max(ref.y1, token.bounding_box.y1)
            if overlap > min(ref.height, token.bounding_box.height) * 0.45:
                line.append(token)
                placed = True
                break
        if not placed:
            lines.append([token])

    result: list[OCRLine] = []
    for index, line_tokens in enumerate(lines):
        line_tokens.sort(key=lambda token: token.bounding_box.x1)
        token_ids = [token.token_id for token in line_tokens]
        text = " ".join(token.text for token in line_tokens).strip()
        x1 = min(token.bounding_box.x1 for token in line_tokens)
        y1 = min(token.bounding_box.y1 for token in line_tokens)
        x2 = max(token.bounding_box.x2 for token in line_tokens)
        y2 = max(token.bounding_box.y2 for token in line_tokens)
        confidence = sum(token.confidence for token in line_tokens) / max(1, len(line_tokens))
        line_id = f"line_{index:04d}"
        for token in line_tokens:
            token.line_id = line_id
            token.reading_order = index
        result.append(
            OCRLine(
                line_id=line_id,
                text=text,
                normalized_text=" ".join(text.upper().split()),
                token_ids=token_ids,
                bounding_box=clamp_box(x1, y1, x2, y2),
                confidence=confidence,
                reading_order=index,
            )
        )
    return result
