from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class Point(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class BoundingBox(BaseModel):
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_order(self) -> BoundingBox:
        if self.x2 < self.x1 or self.y2 < self.y1:
            msg = "Bounding box coordinates must be ordered."
            raise ValueError(msg)
        return self

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2


def clamp_box(x1: float, y1: float, x2: float, y2: float) -> BoundingBox:
    return BoundingBox(
        x1=max(0.0, min(1.0, x1)),
        y1=max(0.0, min(1.0, y1)),
        x2=max(0.0, min(1.0, x2)),
        y2=max(0.0, min(1.0, y2)),
    )
