from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "tests" / "fixtures" / "images"
BENCHMARK_DIR = ROOT / "tests" / "fixtures" / "benchmark"
GOLDEN_DIR = ROOT / "tests" / "fixtures" / "golden"


def main() -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)

    clean = _base_card()
    clean.save(IMAGE_DIR / "synthetic_passport_mrz.png")
    clean.save(BENCHMARK_DIR / "clean_passport_mrz.png")

    clean.rotate(8, expand=True, fillcolor="white").save(IMAGE_DIR / "rotated_text.png")
    clean.rotate(8, expand=True, fillcolor="white").save(BENCHMARK_DIR / "rotated_text.png")

    low_contrast = ImageEnhance.Contrast(clean).enhance(0.35)
    low_contrast.save(IMAGE_DIR / "low_contrast_text.png")
    low_contrast.save(BENCHMARK_DIR / "low_contrast_text.png")

    multilingual = _multilingual_card()
    multilingual.save(IMAGE_DIR / "multilingual_labels.png")
    multilingual.save(BENCHMARK_DIR / "multilingual_labels.png")

    _write_json(
        GOLDEN_DIR / "synthetic_passport_mrz.json",
        {
            "fixture": "synthetic_passport_mrz.png",
            "status": "completed",
            "document_type": "PASSPORT",
            "raw_mrz_lines": [
                "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<",
                "L898902C36UTO7408122F1204159ZE184226B<<<<<10",
            ],
            "expected_fields": {
                "surname": "ERIKSSON",
                "given_names": "ANNA MARIA",
                "date_of_birth": "1974-08-12",
                "sex": "F",
                "date_of_expiry": "2012-04-15",
                "document_number": "L898902C3",
                "issuing_country": "UTO",
                "nationality": "UTO",
            },
        },
    )
    _write_json(
        BENCHMARK_DIR / "manifest.json",
        {
            "fixtures": [
                {"name": "clean_passport_mrz", "path": "clean_passport_mrz.png"},
                {"name": "rotated_text", "path": "rotated_text.png"},
                {"name": "low_contrast_text", "path": "low_contrast_text.png"},
                {"name": "multilingual_labels", "path": "multilingual_labels.png"},
            ]
        },
    )


def _base_card() -> Image.Image:
    image = Image.new("RGB", (1200, 760), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 1160, 720), outline="black", width=3)
    draw.text((90, 90), "SYNTHETIC PASSPORT FIXTURE", fill="black")
    draw.text((90, 160), "Surname: ERIKSSON", fill="black")
    draw.text((90, 220), "Given names: ANNA MARIA", fill="black")
    draw.text((90, 280), "Date of birth: 12 AUG 1974", fill="black")
    draw.text((90, 340), "Document number: L898902C3", fill="black")
    draw.text((90, 590), "P<UTOERIKSSON<<ANNA<MARIA<<<<<<<<<<<<<<<<<<<", fill="black")
    draw.text((90, 650), "L898902C36UTO7408122F1204159ZE184226B<<<<<10", fill="black")
    return image


def _multilingual_card() -> Image.Image:
    image = Image.new("RGB", (1000, 620), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 960, 580), outline="black", width=3)
    draw.text((90, 120), "Nombre / Name: TEST HOLDER", fill="black")
    draw.text((90, 200), "Fecha de nacimiento / Date of birth: 01 JAN 2000", fill="black")
    draw.text((90, 280), "Nationalite / Nationality: UTO", fill="black")
    return image


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
