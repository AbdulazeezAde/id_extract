from idextract.ocr.reading_order import build_reading_order
from idextract.schemas.common import BoundingBox
from idextract.schemas.result import OCRToken


def token(token_id: str, text: str, box: tuple[float, float, float, float]) -> OCRToken:
    return OCRToken(
        token_id=token_id,
        text=text,
        normalized_text=text.upper(),
        confidence=0.9,
        bounding_box=BoundingBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
    )


def test_build_reading_order_groups_lines() -> None:
    lines = build_reading_order(
        [
            token("t2", "DOE", (0.3, 0.1, 0.5, 0.15)),
            token("t1", "Surname", (0.1, 0.1, 0.25, 0.15)),
            token("t3", "DOB", (0.1, 0.3, 0.2, 0.35)),
        ]
    )

    assert [line.text for line in lines] == ["Surname DOE", "DOB"]
