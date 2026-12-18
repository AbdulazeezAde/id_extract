from __future__ import annotations


def clean_mrz_line(line: str) -> str:
    return line.strip().replace(" ", "").upper()
