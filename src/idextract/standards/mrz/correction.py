from __future__ import annotations

SUBSTITUTIONS = {"O": "0", "0": "O", "I": "1", "1": "I", "B": "8", "8": "B", "S": "5", "5": "S"}


def correction_candidates(value: str) -> list[str]:
    candidates = []
    for index, char in enumerate(value):
        replacement = SUBSTITUTIONS.get(char)
        if replacement:
            candidates.append(value[:index] + replacement + value[index + 1 :])
    return candidates
