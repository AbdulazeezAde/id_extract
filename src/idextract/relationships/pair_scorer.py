from __future__ import annotations

from idextract.schemas.result import OCRLine


def score_label_value_pair(label: OCRLine, value: OCRLine) -> float:
    vertical_distance = max(0.0, value.bounding_box.y1 - label.bounding_box.y2)
    horizontal_distance = abs(value.bounding_box.x1 - label.bounding_box.x1)
    return max(0.0, 1.0 - vertical_distance * 2.0 - horizontal_distance)
