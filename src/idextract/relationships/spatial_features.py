from __future__ import annotations

from idextract.schemas.common import BoundingBox


def horizontal_gap(left: BoundingBox, right: BoundingBox) -> float:
    return max(0.0, right.x1 - left.x2)


def vertical_gap(upper: BoundingBox, lower: BoundingBox) -> float:
    return max(0.0, lower.y1 - upper.y2)
