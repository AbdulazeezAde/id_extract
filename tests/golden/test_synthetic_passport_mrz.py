import json
from pathlib import Path

from idextract.standards.mrz.parser import parse_mrz
from idextract.validation.source_reconciliation import fields_from_mrz


def test_synthetic_passport_mrz_golden() -> None:
    golden_path = Path("tests/fixtures/golden/synthetic_passport_mrz.json")
    golden = json.loads(golden_path.read_text(encoding="utf-8"))

    parsed = parse_mrz(golden["raw_mrz_lines"])
    assert parsed is not None
    fields = fields_from_mrz(parsed)

    assert set(golden["expected_fields"]) <= set(fields)
    for field_id, expected in golden["expected_fields"].items():
        assert fields[field_id].normalized_value == expected


def test_fixture_images_exist() -> None:
    image_dir = Path("tests/fixtures/images")
    expected = {
        "synthetic_passport_mrz.png",
        "rotated_text.png",
        "low_contrast_text.png",
        "multilingual_labels.png",
    }

    assert expected <= {path.name for path in image_dir.glob("*.png")}
