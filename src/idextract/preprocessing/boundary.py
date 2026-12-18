from __future__ import annotations

import numpy as np

from idextract.schemas.quality import QualityWarning


class BoundaryResult:
    def __init__(
        self,
        document_image: np.ndarray,
        confidence: float,
        warnings: list[QualityWarning],
    ) -> None:
        self.document_image = document_image
        self.confidence = confidence
        self.warnings = warnings


def detect_and_rectify(image_rgb: np.ndarray) -> BoundaryResult:
    return BoundaryResult(
        document_image=image_rgb,
        confidence=0.45,
        warnings=[
            QualityWarning(
                code="DOCUMENT_BOUNDARY_UNCERTAIN",
                message="A reliable four-corner document boundary was not detected.",
            )
        ],
    )
