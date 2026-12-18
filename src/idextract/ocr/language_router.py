from __future__ import annotations


def choose_language_pack(language_hint: str | None, installed: list[str]) -> str:
    if language_hint and language_hint in installed:
        return language_hint
    return "multilingual" if "multilingual" in installed else installed[0]
