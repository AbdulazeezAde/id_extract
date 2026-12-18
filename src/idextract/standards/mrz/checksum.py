from __future__ import annotations

WEIGHTS = (7, 3, 1)


def char_value(char: str) -> int:
    if char == "<":
        return 0
    if char.isdigit():
        return int(char)
    if "A" <= char <= "Z":
        return ord(char) - ord("A") + 10
    raise ValueError(f"Invalid MRZ character: {char!r}")


def compute_check_digit(value: str) -> str:
    total = 0
    for index, char in enumerate(value.upper()):
        total += char_value(char) * WEIGHTS[index % 3]
    return str(total % 10)


def check_digit_valid(value: str, expected: str) -> bool:
    return compute_check_digit(value) == expected
