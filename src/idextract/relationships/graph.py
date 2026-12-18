from __future__ import annotations


class SpatialGraph:
    def __init__(self) -> None:
        self.edges: list[tuple[str, str, float]] = []
