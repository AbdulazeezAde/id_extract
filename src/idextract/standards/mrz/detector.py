from __future__ import annotations

import re

from idextract.schemas.result import OCRLine

MRZ_CHARS = re.compile(r"^[A-Z0-9<]{25,44}$")
MRZ_TRANSLATION = str.maketrans(
    {
        "«": "<",
        "‹": "<",
        "＜": "<",
        "K": "<",
        "\u2220": "<",
    }
)


def detect_mrz_lines(lines: list[OCRLine]) -> list[str]:
    candidates = [
        normalized
        for line in lines
        if _is_lower_document_line(line)
        for normalized in [_normalize_mrz_candidate(line.normalized_text)]
        if _is_probable_mrz(normalized)
    ]
    for count, length in ((2, 44), (2, 36), (3, 30)):
        window = [
            _right_pad_mrz(line, length)
            for line in candidates
            if _compatible_length(line, length)
        ]
        if len(window) >= count:
            return window[-count:]
    return []


def _normalize_mrz_candidate(text: str) -> str:
    normalized = text.upper().translate(MRZ_TRANSLATION).replace(" ", "").strip().strip("-_.,")
    if len(normalized) >= 5 and normalized.startswith("PP") and normalized[2:5].isalpha():
        normalized = "P<" + normalized[2:]
    return normalized


def _is_lower_document_line(line: OCRLine) -> bool:
    return line.bounding_box.y1 >= 0.55 or "<" in line.normalized_text


def _is_probable_mrz(text: str) -> bool:
    if "<" not in text or not MRZ_CHARS.match(text):
        return False
    filler_ratio = text.count("<") / max(1, len(text))
    alnum_ratio = sum(char.isalnum() for char in text) / max(1, len(text))
    return filler_ratio >= 0.12 and alnum_ratio >= 0.35


def _compatible_length(text: str, expected: int) -> bool:
    if len(text) == expected:
        return True
    minimum = {44: 30, 36: 30, 30: 25}[expected]
    return minimum <= len(text) < expected


def _right_pad_mrz(text: str, expected: int) -> str:
    if len(text) >= expected:
        return text[:expected]
    return text + ("<" * (expected - len(text)))
