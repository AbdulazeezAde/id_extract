from idextract.schemas.common import BoundingBox
from idextract.schemas.result import OCRLine
from idextract.standards.mrz.detector import detect_mrz_lines


def line(text: str, y1: float) -> OCRLine:
    return OCRLine(
        line_id=f"line_{y1}",
        text=text,
        normalized_text=text,
        token_ids=[],
        bounding_box=BoundingBox(x1=0.0, y1=y1, x2=1.0, y2=y1 + 0.04),
        confidence=0.9,
        reading_order=0,
    )


def test_detect_mrz_lines_right_pads_dropped_td3_fillers() -> None:
    detected = detect_mrz_lines(
        [
            line("HEADER", 0.2),
            line("P<UTOERIKSSON<<ANNA<MARIA<<<<<<", 0.78),
            line("L898902C36UTO7408122F1204159ZE184226B<<<<<<", 0.84),
        ]
    )

    assert len(detected) == 2
    assert all(len(item) == 44 for item in detected)
    assert detected[0].startswith("P<UTO")
    assert detected[1].startswith("L898902C36")


def test_detect_mrz_lines_normalizes_passport_crop_ocr_confusions() -> None:
    detected = detect_mrz_lines(
        [
            line("PPCANMARTIN<<SARAH<<<<<<<<<<<<<<<<<<<<<<<< -", 0.78),
            line("P123456AA0CAN9008010F3301144<<<<<<\u2220<<<<<<<06", 0.84),
        ]
    )

    assert detected == [
        "P<CANMARTIN<<SARAH<<<<<<<<<<<<<<<<<<<<<<<<<<",
        "P123456AA0CAN9008010F3301144<<<<<<<<<<<<<<06",
    ]
