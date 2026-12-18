from __future__ import annotations

from idextract import ExtractorConfig, IDExtractor

_extractor = IDExtractor(ExtractorConfig())
_ready = False


def get_extractor() -> IDExtractor:
    return _extractor


def warmup_extractor() -> None:
    global _ready
    _extractor.warmup()
    _ready = True


def is_ready() -> bool:
    return _ready
