from __future__ import annotations

import numpy as np


class BarcodeDecoder:
    name = "optional_zxing_cpp"

    def decode(self, image_rgb: np.ndarray) -> list[str]:
        try:
            import zxingcpp  # type: ignore[import-not-found]
        except Exception:
            return []
        results = zxingcpp.read_barcodes(image_rgb)
        return [str(result.text) for result in results if getattr(result, "text", None)]
