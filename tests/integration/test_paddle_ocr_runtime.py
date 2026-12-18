import pytest
from PIL import Image, ImageDraw

from idextract import ExtractorConfig, IDExtractor

pytest.importorskip("paddleocr")


def test_paddle_runtime_extracts_tokens_from_generated_image() -> None:
    image = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(image)
    draw.text((80, 100), "Surname: DOE", fill="black")
    draw.text((80, 180), "DOB: 12 JAN 1998", fill="black")

    extractor = IDExtractor(ExtractorConfig(ocr_backend="paddle", return_raw_ocr=True))
    result = extractor.extract(image)

    assert result.raw_ocr is not None
    assert len(result.raw_ocr) > 0
    assert all(0.0 <= token.confidence <= 1.0 for token in result.raw_ocr)
    assert all(
        0.0 <= token.bounding_box.x1 <= token.bounding_box.x2 <= 1.0
        for token in result.raw_ocr
    )
