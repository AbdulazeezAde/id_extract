from __future__ import annotations

import cv2
import numpy as np

from idextract.schemas.quality import QualityReport, QualityWarning


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def assess_quality(image_rgb: np.ndarray, *, document_coverage: float = 1.0) -> QualityReport:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blur_raw = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur_score = _clamp(blur_raw / 400.0)

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    bright_low_sat = (hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 35)
    glare_ratio = float(bright_low_sat.mean())
    glare_score = _clamp(1.0 - glare_ratio * 8.0)

    mean = float(gray.mean()) / 255.0
    dark_ratio = float((gray < 20).mean())
    bright_ratio = float((gray > 245).mean())
    exposure_score = _clamp(1.0 - abs(mean - 0.5) * 1.5 - max(dark_ratio, bright_ratio))

    contrast_score = _clamp(float(gray.std()) / 80.0)
    overall = _clamp(
        0.25 * blur_score
        + 0.2 * glare_score
        + 0.25 * exposure_score
        + 0.2 * contrast_score
        + 0.1 * document_coverage
    )

    warnings: list[QualityWarning] = []
    if blur_score < 0.35:
        warnings.append(QualityWarning(code="IMAGE_BLUR_LOW", message="The image appears blurred."))
    if glare_score < 0.55:
        warnings.append(QualityWarning(code="IMAGE_GLARE_HIGH", message="Glare may obscure text."))
    if exposure_score < 0.4:
        warnings.append(
            QualityWarning(code="IMAGE_EXPOSURE_POOR", message="Image exposure is poor.")
        )

    return QualityReport(
        overall_score=overall,
        blur_score=blur_score,
        glare_score=glare_score,
        exposure_score=exposure_score,
        contrast_score=contrast_score,
        document_coverage=document_coverage,
        cropped_edges=False,
        warnings=warnings,
    )
